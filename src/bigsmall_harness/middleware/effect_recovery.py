"""G4 Effect-Dependency Ledger & Bounded Local Recovery middleware."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from bigsmall_harness.core.recovery import (
    ActionNode,
    CompletedActionLedger,
    EffectDependencyPlanner,
    RecoveryPlan,
)
from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
    MiddlewareOutcome,
)
from bigsmall_harness.schemas import StepFeedback


class EffectRecoveryMiddleware(HarnessMiddleware):
    """Protects committed irreversible actions and computes minimal local DAG repair plans."""

    name = "effect_recovery"

    def __init__(
        self,
        *,
        task_nodes: Iterable[ActionNode] = (),
        local_skills: Iterable[str] = (
            "MOVE_ABOVE",
            "APPROACH",
            "GRASP",
            "LIFT",
            "PLACE",
            "RELEASE",
        ),
        max_local_retries: int = 2,
    ) -> None:
        self._nodes = {node.step_id: node for node in task_nodes}
        self._ledger = CompletedActionLedger()
        self._planner = (
            EffectDependencyPlanner(
                self._nodes.values(),
                local_skills=local_skills,
                max_local_retries=max_local_retries,
            )
            if self._nodes
            else None
        )
        self._local_recoveries = 0

    @property
    def ledger(self) -> CompletedActionLedger:
        return self._ledger

    @property
    def completed_resubmissions(self) -> int:
        return self._ledger.completed_resubmissions

    @property
    def local_recoveries(self) -> int:
        return self._local_recoveries

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        step_id = ctx.action.step_id
        allowed = self._ledger.audit_dispatch(step_id, ctx.observation.active_effects)
        if not allowed:
            return MiddlewareDecision(
                middleware=self.name,
                outcome="REJECT",
                reasons=("IRREVERSIBLE_STEP_ALREADY_COMMITTED",),
                metadata={
                    "step_id": step_id,
                    "completed_resubmissions": self._ledger.completed_resubmissions,
                },
            )
        return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

    def after_step(self, ctx: ActionContext, feedback: StepFeedback) -> MiddlewareDecision:
        obs = feedback.observation or ctx.observation
        action = ctx.action
        node = self._nodes.get(action.step_id)
        if node is None and action.effects:
            node = ActionNode(
                step_id=action.step_id,
                skill=(action.skill_name or action.kind).upper(),
                irreversible=action.irreversible,
                preconditions=action.preconditions,
                effects=action.effects,
                depends_on=(),
            )

        if feedback.accepted and node is not None and node.effects:
            all_verified = all(obs.active_effects.get(eff) is True for eff in node.effects)
            if all_verified:
                evidence_hash = hashlib.sha256(
                    f"{obs.observation_id}:{node.step_id}:{obs.sim_time_s}".encode()
                ).hexdigest()[:16]
                self._ledger.record_committed(node, obs.sim_time_s, evidence_hash)
                return MiddlewareDecision(
                    middleware=self.name,
                    outcome="ALLOW",
                    reasons=("STEP_POSTCONDITIONS_COMMITTED",),
                    metadata={"committed_step": node.step_id},
                )

            broken = tuple(eff for eff in node.effects if obs.active_effects.get(eff) is not True)
            plan = self.plan_recovery(
                broken_effects=broken,
                retries_used=ctx.local_retries_used,
                now_sim_s=obs.sim_time_s,
                recovery_deadline_sim_s=ctx.recovery_deadline_sim_s,
                safety_violation=feedback.safety_violation,
            )
            if plan is not None:
                if plan.mode == "LOCAL_BOUNDED":
                    self._local_recoveries += 1
                    return MiddlewareDecision(
                        middleware=self.name,
                        outcome="LOCAL_RECOVER",
                        reasons=("BOUNDED_LOCAL_RECOVERY_PLANNED",),
                        metadata={
                            "steps_to_run": list(plan.steps_to_run),
                            "preserved_steps": list(plan.preserved_steps),
                        },
                    )
                outcome: MiddlewareOutcome = (
                    "SAFE_STOP" if plan.mode == "SAFE_STOP" else "ESCALATE_CLOUD"
                )
                return MiddlewareDecision(
                    middleware=self.name,
                    outcome=outcome,
                    reasons=(f"RECOVERY_PLAN_{plan.mode}",),
                    metadata={"preserved_steps": list(plan.preserved_steps)},
                )
        return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

    def plan_recovery(
        self,
        *,
        broken_effects: Iterable[str],
        retries_used: int,
        now_sim_s: float,
        recovery_deadline_sim_s: float,
        safety_violation: bool = False,
    ) -> RecoveryPlan | None:
        if self._planner is None:
            return None
        return self._planner.plan(
            self._ledger,
            broken_effects,
            retries_used=retries_used,
            now_sim_s=now_sim_s,
            recovery_deadline_sim_s=recovery_deadline_sim_s,
            safety_violation=safety_violation,
        )
