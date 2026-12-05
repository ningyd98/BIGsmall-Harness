"""Execute skill plans against observed predicates and the G4 recovery ledger."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass, field, replace
from graphlib import TopologicalSorter
from threading import Lock, Thread
from time import monotonic
from typing import Any

from bigsmall_harness.core.recovery import (
    ActionNode,
    CompletedActionLedger,
    EffectDependencyPlanner,
)
from bigsmall_harness.perception.models import WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.skills.base import (
    RegisteredSkill,
    SkillContext,
    SkillExecutionResult,
    SkillRegistry,
    SkillStatus,
)

_TERMINAL_REJECTION_CODES = frozenset(
    {
        "CANCELLED",
        "MISSION_CANCELLED",
        "HITL_CANCELLED",
        "HITL_REJECTED",
        "HITL_REQUIRED",
        "HITL_TIMEOUT",
        "ESTOPPED",
        "EMERGENCY_STOP_ENGAGED",
        "NON_FINITE_POSE",
        "WORKSPACE_BOUND_EXCEEDED",
        "DELTA_STEP_EXCEEDS_LIMIT",
        "TCP_VELOCITY_LIMIT_EXCEEDED",
        "IRREVERSIBLE_STEP_ALREADY_COMMITTED",
    }
)


@dataclass(frozen=True)
class SkillStep:
    step_id: str
    skill_name: str
    inputs: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class _DAG:
    steps: dict[str, SkillStep]
    skills: dict[str, RegisteredSkill]
    nodes: dict[str, ActionNode]
    order: tuple[str, ...]

    @classmethod
    def build(cls, steps: Iterable[SkillStep], registry: SkillRegistry) -> _DAG:
        by_id: dict[str, SkillStep] = {}
        for step in steps:
            if not step.step_id.strip() or step.step_id in by_id:
                raise ValueError(f"empty or duplicate skill step ID: {step.step_id!r}")
            by_id[step.step_id] = step
        edges = {step_id: step.depends_on for step_id, step in by_id.items()}
        if any(dep not in by_id for dependencies in edges.values() for dep in dependencies):
            raise ValueError("skill dependency references unknown step")
        order = tuple(TopologicalSorter(edges).static_order())
        skills = {key: registry.get(step.skill_name) for key, step in by_id.items()}
        nodes = {}
        for key, registered in skills.items():
            spec = registered.spec
            nodes[key] = ActionNode(
                key,
                spec.name,
                spec.irreversible,
                spec.preconditions,
                spec.postconditions,
                edges[key],
            )
        return cls(by_id, skills, nodes, order)

    def ancestors(self, step_id: str) -> set[str]:
        pending = list(self.nodes[step_id].depends_on)
        found: set[str] = set()
        while pending:
            parent = pending.pop()
            if parent not in found:
                found.add(parent)
                pending.extend(self.nodes[parent].depends_on)
        return found


@dataclass(frozen=True)
class _Attempt:
    result: SkillExecutionResult
    recoverable: bool = False
    safe_stop: bool = False
    restore_after_drop: bool = False


@dataclass(frozen=True)
class _Recovery:
    repairs: tuple[str, ...]
    fallback: _DAG | None = None


def _missing(predicates: dict[str, bool], conditions: Iterable[str]) -> tuple[str, ...]:
    return tuple(condition for condition in conditions if predicates.get(condition) is not True)


class SkillDAGExecutor:
    """Run a mission DAG using a synchronous, middleware-protected dispatch boundary.

    Keep one executor per mission. Its ledger and dispatch guards persist if the
    mission plan is submitted again. Skill timeouts cover action generation and
    payload validation. Dispatch and any operator wait are owned by the caller.
    """

    def __init__(
        self,
        registry: SkillRegistry,
        get_context: Callable[[], SkillContext],
        dispatch: Callable[[ActionPayload, ObservationPayload, bool], StepFeedback],
        *,
        emit: Callable[[str, dict[str, Any]], None] | None = None,
        max_retries: int = 2,
        autonomous_skills: Iterable[str] = (),
        allow_simulated_grasp_recovery: bool = False,
    ) -> None:
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("invalid local retry limit")
        self._registry = registry
        self._get_context = get_context
        self._dispatch = dispatch
        self._emit = emit
        self._max_retries = max_retries
        self._autonomous_skills = frozenset(autonomous_skills)
        self._allow_simulated_grasp_recovery = allow_simulated_grasp_recovery
        self._ledger = CompletedActionLedger()
        self._local_recoveries = 0
        self._protected_steps: set[str] = set()
        self._generation_worker: Thread | None = None
        self._execution_lock = Lock()

    @property
    def ledger(self) -> CompletedActionLedger:
        return self._ledger

    @property
    def completed_resubmissions(self) -> int:
        return self._ledger.completed_resubmissions

    @property
    def local_recoveries(self) -> int:
        return self._local_recoveries

    def execute(self, steps: Iterable[SkillStep]) -> tuple[SkillExecutionResult, ...]:
        with self._execution_lock:
            dag = _DAG.build(steps, self._registry)
            for node in dag.nodes.values():
                self._ledger.is_committed(node)  # Reject conflicting identities before dispatch.
            results: dict[str, SkillExecutionResult] = {}
            stopped = False
            for step_id in dag.order:
                if stopped:
                    results[step_id] = SkillExecutionResult(
                        skill_name=dag.nodes[step_id].skill,
                        status="BLOCKED",
                        error_message="execution stopped after an upstream failure",
                        metadata={"step_id": step_id, "reason": "DAG_STOPPED"},
                    )
                    self._publish_step_status(dag.nodes[step_id], "BLOCKED", "DAG_STOPPED")
                else:
                    self._run_with_recovery(dag, step_id, results)
                    stopped = results[step_id].status != "SUCCEEDED"
            return tuple(results[step_id] for step_id in dag.order)

    def _run_with_recovery(
        self, dag: _DAG, step_id: str, results: dict[str, SkillExecutionResult]
    ) -> None:
        fallback_used = False
        while True:
            attempt = self._run_step(dag, step_id)
            previous = results.get(step_id)
            results[step_id] = (
                attempt.result
                if previous is None
                else replace(
                    attempt.result,
                    actions_emitted=previous.actions_emitted + attempt.result.actions_emitted,
                )
            )
            if not (attempt.recoverable or attempt.safe_stop):
                return
            recovery = self._plan_recovery(dag, step_id, attempt, fallback_used=fallback_used)
            if recovery is None:
                return
            if recovery.fallback is not None:
                fallback_used = True
                (fallback_id,) = recovery.fallback.order
                fallback_attempt = self._run_step(recovery.fallback, fallback_id)
                fallback = fallback_attempt.result
                results[step_id] = replace(
                    results[step_id],
                    actions_emitted=results[step_id].actions_emitted + fallback.actions_emitted,
                )
                if fallback.status != "SUCCEEDED":
                    if fallback_attempt.safe_stop:
                        self._plan_recovery(
                            recovery.fallback, fallback_id, fallback_attempt, fallback_used=True
                        )
                    results[step_id] = replace(
                        results[step_id],
                        status=fallback.status,
                        error_message=fallback.error_message,
                        metadata={
                            **results[step_id].metadata,
                            "reason": fallback.metadata["reason"],
                            "fallback_skill": fallback.skill_name,
                        },
                    )
                    return
                if attempt.restore_after_drop:
                    node = dag.nodes[step_id]
                    world = self._get_context().world_state
                    if _missing(world.predicates, node.effects):
                        results[step_id] = replace(
                            results[step_id], error_message="重抓后未能核验原技能效果"
                        )
                        return
                    self._commit(node, world)
                    self._publish_step_status(node, "SUCCEEDED", "VERIFIED_BY_FALLBACK")
                    results[step_id] = replace(
                        results[step_id],
                        status="SUCCEEDED",
                        error_message=None,
                        verified_postconditions=node.effects,
                        metadata={
                            "step_id": step_id,
                            "reason": "VERIFIED_BY_FALLBACK",
                            "fallback_skill": fallback.skill_name,
                        },
                    )
                    return
            for repair in recovery.repairs:
                self._run_with_recovery(dag, repair, results)
                if results[repair].status != "SUCCEEDED":
                    return

    def _run_step(self, dag: _DAG, step_id: str) -> _Attempt:
        node = dag.nodes[step_id]
        registered = dag.skills[step_id]
        emitted: list[ActionPayload] = []
        self._publish_step_status(node, "RUNNING")

        def outcome(
            status: SkillStatus,
            reason: str,
            *,
            verified: tuple[str, ...] = (),
            error: str | None = None,
            recoverable: bool = False,
            safe_stop: bool = False,
            restore_after_drop: bool = False,
        ) -> _Attempt:
            self._publish_step_status(node, status, reason)
            return _Attempt(
                SkillExecutionResult(
                    node.skill,
                    status,
                    tuple(emitted),
                    verified,
                    error,
                    {"step_id": step_id, "reason": reason},
                ),
                recoverable,
                safe_stop,
                restore_after_drop,
            )

        context = self._get_context()
        predicates = context.world_state.predicates
        if step_id in self._protected_steps or (
            node.irreversible and self._ledger.is_committed(node)
        ):
            if self._ledger.is_committed(node) and not _missing(predicates, node.effects):
                return outcome("SUCCEEDED", "PRESERVED_COMMIT", verified=node.effects)
            return outcome(
                "NEEDS_RECOVERY",
                "IRREVERSIBLE_STEP_PROTECTED",
                error="step may have changed the physical world and cannot be repeated",
            )
        if unmet := _missing(predicates, node.preconditions):
            return outcome(
                "BLOCKED", "PRECONDITION_UNMET", error=", ".join(unmet), recoverable=True
            )

        try:
            actions = self._generate(registered, context, dag.steps[step_id].inputs)
        except TimeoutError as exc:
            return outcome("FAILED", "SKILL_TIMEOUT", error=str(exc))
        except Exception as exc:
            return outcome(
                "NEEDS_RECOVERY",
                "SKILL_GENERATION_FAILED",
                error=f"{type(exc).__name__}: {exc}",
                recoverable=True,
            )

        for index, proposal in enumerate(actions):
            current = self._get_context()
            action = proposal.model_copy(
                update={
                    "step_id": f"{step_id}:{index}",
                    "irreversible": node.irreversible or proposal.irreversible,
                    "source_observation_id": context.observation.observation_id,
                    "source_context_hash": context.observation.context_hash,
                }
            )
            if index == 0 and (
                unmet := _missing(current.world_state.predicates, node.preconditions)
            ):
                return outcome(
                    "BLOCKED", "PRECONDITION_UNMET", error=", ".join(unmet), recoverable=True
                )
            emitted.append(action)
            try:
                feedback = self._dispatch(
                    action,
                    context.observation,
                    registered.spec.requires_hitl and node.skill not in self._autonomous_skills,
                )
            except Exception as exc:
                self._protected_steps.add(step_id)
                return outcome(
                    "FAILED", "DISPATCH_UNCONFIRMED", error=f"{type(exc).__name__}: {exc}"
                )
            if (
                feedback.safety_violation
                or (feedback.accepted and action.irreversible)
                or (not feedback.accepted and feedback.physics_steps)
            ):
                self._protected_steps.add(step_id)
            code = feedback.error_code or ""
            if feedback.safety_violation or (
                not feedback.accepted
                and (
                    feedback.details.get("recovery_allowed") is False
                    or code in _TERMINAL_REJECTION_CODES
                    or code.startswith("SAFETY_BYPASS_REJECTED:")
                )
            ):
                return outcome(
                    "BLOCKED",
                    code or "DISPATCH_BLOCKED",
                    error=feedback.message or "dispatch stopped the skill",
                    safe_stop=True,
                )
            if not feedback.accepted:
                restore_after_drop = self._confirmed_grasp_drop(
                    action, context.observation, feedback
                )
                return outcome(
                    "NEEDS_RECOVERY",
                    feedback.error_code or "DISPATCH_REJECTED",
                    error=feedback.message or "action was rejected",
                    recoverable=restore_after_drop or step_id not in self._protected_steps,
                    restore_after_drop=restore_after_drop,
                )

        observed = self._get_context().world_state
        unmet = _missing(observed.predicates, node.effects)
        verified = tuple(effect for effect in node.effects if effect not in unmet)
        if unmet:
            return outcome(
                "NEEDS_RECOVERY",
                "POSTCONDITION_UNVERIFIED",
                verified=verified,
                error=", ".join(unmet),
                recoverable=step_id not in self._protected_steps,
            )
        if verified:
            self._commit(node, observed)
        return outcome("SUCCEEDED", "VERIFIED", verified=verified)

    def _publish_step_status(self, node: ActionNode, status: str, reason: str = "") -> None:
        if self._emit is not None:
            self._emit(
                "skill_step_status",
                {
                    "step_id": node.step_id,
                    "skill_name": node.skill,
                    "status": status,
                    "reason": reason,
                },
            )

    def _confirmed_grasp_drop(
        self, action: ActionPayload, source: ObservationPayload, feedback: StepFeedback
    ) -> bool:
        observed = feedback.observation
        return (
            self._allow_simulated_grasp_recovery
            and action.skill_name == "GRASP"
            and not action.irreversible
            and feedback.error_code == "GRASP_SLIP"
            and feedback.physics_steps > 0
            and observed is not None
            and observed.episode_id == source.episode_id
            and observed.clock_domain == source.clock_domain == "SIM_TIME_V1"
            and observed.sim_time_s >= source.sim_time_s
            and not observed.estop_engaged
            and observed.active_effects.get("target_dropped") is True
            and observed.active_effects.get("holding_object") is False
        )

    def _commit(self, node: ActionNode, observed: WorldState) -> None:
        evidence = hashlib.sha256(
            f"{observed.state_id}:{observed.observation_id}:{node.step_id}".encode()
        ).hexdigest()[:16]
        self._ledger.record_committed(node, observed.timestamp_s, evidence)
        self._publish_ledger()

    def _generate(
        self, registered: RegisteredSkill, context: SkillContext, inputs: dict[str, Any]
    ) -> tuple[ActionPayload, ...]:
        if self._generation_worker is not None and self._generation_worker.is_alive():
            raise TimeoutError("a timed-out skill worker is still running")
        future: Future[tuple[ActionPayload, ...]] = Future()
        timeout = registered.spec.timeout_s
        deadline = monotonic() + timeout

        def generate() -> None:
            try:
                snapshot = replace(
                    context,
                    world_state=context.world_state.model_copy(deep=True),
                    observation=context.observation.model_copy(deep=True),
                )
                proposals = iter(registered.implementation(snapshot, deepcopy(inputs)))
                actions: list[ActionPayload] = []
                try:
                    for proposal in proposals:
                        if monotonic() >= deadline:
                            raise TimeoutError("skill generation timed out")
                        if not isinstance(proposal, ActionPayload):
                            raise TypeError("skill must emit ActionPayload values")
                        actions.append(
                            ActionPayload.model_validate(deepcopy(proposal.model_dump()))
                        )
                finally:
                    close = getattr(proposals, "close", None)
                    if close is not None:
                        close()
            except Exception as exc:
                future.set_exception(exc)
            except BaseException as exc:
                future.set_exception(RuntimeError(f"skill exited with {type(exc).__name__}"))
            else:
                future.set_result(tuple(actions))

        worker = Thread(target=generate, name=f"skill-{registered.spec.name}", daemon=True)
        self._generation_worker = worker
        worker.start()
        try:
            actions = future.result(timeout=max(0.0, deadline - monotonic()))
        except TimeoutError:
            raise TimeoutError(f"skill exceeded its {timeout:g}s generation timeout") from None
        # Publishing the result is the worker's last operation. A completed worker
        # cannot generate further actions for this execution.
        self._generation_worker = None
        if monotonic() >= deadline:
            raise TimeoutError(f"skill exceeded its {timeout:g}s generation timeout")
        return actions

    def _plan_recovery(
        self, dag: _DAG, step_id: str, attempt: _Attempt, *, fallback_used: bool
    ) -> _Recovery | None:
        current = self._get_context().world_state
        failed = dag.nodes[step_id]
        fallback = None
        if attempt.restore_after_drop:
            # The original action advanced physics. Recover through a new skill ID while
            # keeping that action protected, even if the recovery succeeds.
            if not fallback_used:
                fallback = self._fallback_dag(
                    dag, step_id, current.predicates, restore_postconditions=True
                )
            repairs: set[str] = set()
            repairable = fallback is not None
            scope = repairs
        else:
            repairs, repairable = self._find_repairs(dag, step_id, current.predicates)
            if not repairable and not fallback_used and not attempt.safe_stop:
                fallback = self._fallback_dag(dag, step_id, current.predicates)
                if fallback is not None:
                    fallback_node = fallback.nodes[fallback.order[0]]
                    predicted = current.predicates | dict.fromkeys(fallback_node.effects, True)
                    repairs, repairable = self._find_repairs(dag, step_id, predicted)
            scope = repairs | {step_id}

        # The core planner works on a local graph. Retain real observation evidence
        # for each committed node when projecting away unrelated dependencies.
        original_commits = self._ledger.summary()["committed_steps"]
        local_ledger = CompletedActionLedger()
        projected = []
        if fallback is not None:
            (fallback_id,) = fallback.order
            projected.append(fallback.nodes[fallback_id])
        for key in dag.order:
            if key not in scope:
                continue
            node = replace(
                dag.nodes[key],
                depends_on=tuple(dep for dep in dag.nodes[key].depends_on if dep in scope),
            )
            projected.append(node)
            if commit := original_commits.get(key):
                local_ledger.record_committed(
                    node, commit["verified_at_sim_s"], commit["evidence_hash"]
                )
        planner = EffectDependencyPlanner(
            projected, (node.skill for node in projected), self._max_retries
        )
        broken = set(_missing(current.predicates, (*failed.preconditions, *failed.effects)))
        for key in repairs:
            node = dag.nodes[key]
            broken.update(_missing(current.predicates, (*node.preconditions, *node.effects)))
        plan = planner.plan(
            local_ledger,
            broken,
            retries_used=self._local_recoveries,
            now_sim_s=current.timestamp_s,
            recovery_deadline_sim_s=float("inf"),
            safety_violation=attempt.safe_stop,
        )
        # A confirmed nonexecution can require retrying the failed step even
        # when no declared predicate is missing.
        mode = plan.mode
        if mode == "LOCAL_BOUNDED" and (
            not repairable
            or not self._protected_steps.isdisjoint(scope)
            or self._local_recoveries >= self._max_retries
        ):
            mode = "ESCALATE_CLOUD"
        steps_to_run = tuple(
            key
            for key in dag.order
            if (key == step_id and not attempt.restore_after_drop)
            or (key in repairs and key in plan.steps_to_run)
        )
        if fallback is not None:
            steps_to_run = fallback.order + steps_to_run
        restarting = set(steps_to_run) if mode == "LOCAL_BOUNDED" else set()
        preserved = tuple(key for key in original_commits if key not in restarting)
        self._ledger.set_preserved(preserved)
        if mode == "LOCAL_BOUNDED":
            self._local_recoveries += 1
        if self._emit is not None:
            self._emit(
                "g4_recovery",
                {
                    "mode": mode,
                    "failed_step_id": step_id,
                    "steps_to_run": list(steps_to_run) if mode == "LOCAL_BOUNDED" else [],
                    "preserved_steps": list(preserved),
                    "local_recoveries": self._local_recoveries,
                },
            )
        self._publish_ledger()
        if mode != "LOCAL_BOUNDED":
            return None
        return _Recovery(tuple(key for key in steps_to_run if key in repairs), fallback)

    def _fallback_dag(
        self,
        dag: _DAG,
        step_id: str,
        predicates: dict[str, bool],
        *,
        restore_postconditions: bool = False,
    ) -> _DAG | None:
        original = dag.skills[step_id].spec
        if original.fallback_skill is None or original.fallback_skill == original.name:
            return None
        try:
            fallback = self._registry.get(original.fallback_skill)
        except KeyError:
            return None
        spec = fallback.spec
        effects = set(spec.postconditions)
        if restore_postconditions:
            applicable = bool(original.postconditions) and effects.issuperset(
                original.postconditions
            )
        else:
            applicable = not effects.isdisjoint(_missing(predicates, original.preconditions))
        if not applicable or _missing(predicates, spec.preconditions):
            return None
        fallback_id = f"{step_id}:fallback"
        while fallback_id in dag.steps:
            fallback_id += ":fallback"
        node = ActionNode(
            fallback_id, spec.name, spec.irreversible, spec.preconditions, spec.postconditions, ()
        )
        if fallback_id in self._protected_steps or (
            node.irreversible and self._ledger.is_committed(node)
        ):
            return None
        fallback = replace(
            fallback,
            spec=replace(spec, requires_hitl=(original.requires_hitl or spec.requires_hitl)),
        )
        step = SkillStep(fallback_id, spec.name, dag.steps[step_id].inputs)
        return _DAG(
            {fallback_id: step}, {fallback_id: fallback}, {fallback_id: node}, (fallback_id,)
        )

    def _find_repairs(
        self, dag: _DAG, step_id: str, predicates: dict[str, bool]
    ) -> tuple[set[str], bool]:
        order = {key: index for index, key in enumerate(dag.order)}

        def available_before(key: str, repairs: set[str]) -> dict[str, bool]:
            available = dict(predicates)
            for repair in repairs:
                if order[repair] < order[key]:
                    available.update(dict.fromkeys(dag.nodes[repair].effects, True))
            return available

        def collect(key: str, repairs: set[str]) -> set[str] | None:
            preconditions = dag.nodes[key].preconditions
            ancestors = dag.ancestors(key)
            for effect in preconditions:
                if available_before(key, repairs).get(effect) is True:
                    continue
                for candidate in reversed(dag.order):
                    if candidate not in ancestors or candidate in self._protected_steps:
                        continue
                    node = dag.nodes[candidate]
                    if effect not in node.effects:
                        continue
                    observed_drop = (
                        self._allow_simulated_grasp_recovery
                        and predicates.get("target_dropped") is True
                        and "holding_object" in node.effects
                    )
                    if (node.irreversible or observed_drop) and self._ledger.is_committed(node):
                        continue
                    prerequisites = collect(candidate, repairs)
                    if prerequisites is not None:
                        repairs = prerequisites | {candidate}
                        break
                else:
                    return None
            return repairs

        repairs = collect(step_id, set())
        if repairs is None:
            return set(), False
        # A producer selected for a later predicate may also satisfy one that
        # already had a producer. Keep only steps needed in execution order.
        for key in reversed(dag.order):
            if key not in repairs:
                continue
            reduced = repairs - {key}
            if all(
                not _missing(available_before(target, reduced), dag.nodes[target].preconditions)
                for target in reduced | {step_id}
            ):
                repairs = reduced
        return repairs, True

    def _publish_ledger(self) -> None:
        if self._emit is not None:
            self._emit(
                "g4_ledger", {**self._ledger.summary(), "local_recoveries": self._local_recoveries}
            )
