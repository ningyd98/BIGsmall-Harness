from __future__ import annotations

from collections.abc import Iterable
from threading import Event
from time import monotonic
from typing import Any

import pytest

from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.skills import SkillContext, SkillDAGExecutor, SkillRegistry, SkillStep, skill
from bigsmall_harness.tools.toolkit import Toolkit, ToolResult


class Scene:
    def __init__(self) -> None:
        self.predicates: dict[str, bool] = {}
        self.actions: list[tuple[str, bool]] = []

    def context(self) -> SkillContext:
        from bigsmall_harness.perception.models import WorldState

        observed = len(self.actions)
        observation = ObservationPayload(
            observation_id=f"obs-{observed}",
            episode_id="test",
            step_index=observed,
            sim_time_s=float(observed),
            wall_time_s=0,
            context_hash=f"hash-{observed}",
        )
        state = WorldState(
            state_id=f"state-{observed}",
            clock_domain=observation.clock_domain,
            timestamp_s=observation.sim_time_s,
            predicates=dict(self.predicates),
            observation_id=observation.observation_id,
        )
        return SkillContext(state, observation)

    def dispatch(
        self,
        action: ActionPayload,
        observation: ObservationPayload,
        requires_hitl: bool,
    ) -> StepFeedback:
        self.actions.append((action.action_id, requires_hitl))
        if action.action_id == "finish" and self.actions.count(("finish", True)) == 1:
            self.predicates["ready"] = False
            return StepFeedback(accepted=False, sim_time_s=observation.sim_time_s)
        self.predicates.update(dict.fromkeys(action.effects, True))
        return StepFeedback(accepted=True, sim_time_s=observation.sim_time_s)


def test_registry_loads_decorated_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    @skill(name="inspect", description="Read the scene", version="2", requires_hitl=True)
    def inspect(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return ()

    class Plugin:
        def load(self) -> object:
            return inspect

    def entry_points(*, group: str) -> tuple[Plugin, ...]:
        assert group == "bigsmall_harness.skills"
        return (Plugin(),)

    monkeypatch.setattr("importlib.metadata.entry_points", entry_points)
    registry = SkillRegistry()
    registry.discover()
    assert [spec.name for spec in registry.list()] == ["inspect"]
    assert registry.get("inspect").implementation is inspect
    assert registry.get("inspect").spec.requires_hitl
    assert registry.discover() == ()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(inspect)


def test_observed_drop_after_commit_uses_local_recovery_without_repeating_grasp() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="grasp", postconditions=("holding_object",), fallback_skill="recover")
    def grasp(_: SkillContext, __: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="grasp", kind="skill", effects=("holding_object",)),)

    @skill(name="recover", preconditions=("target_dropped",), postconditions=("holding_object",))
    def recover(_: SkillContext, __: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="recover", kind="skill", effects=("holding_object",)),)

    @skill(
        name="place",
        preconditions=("holding_object",),
        postconditions=("object_at_goal",),
        fallback_skill="recover",
        irreversible=True,
    )
    def place(_: SkillContext, __: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="place", kind="skill", effects=("object_at_goal",)),)

    for implementation in (grasp, recover, place):
        registry.register(implementation)

    def emit(event: str, payload: dict[str, Any]) -> None:
        if (
            event == "g4_ledger"
            and "pick" in payload["committed_steps"]
            and len(scene.actions) == 1
        ):
            scene.predicates.update(holding_object=False, target_dropped=True)

    executor = SkillDAGExecutor(
        registry, scene.context, scene.dispatch, emit=emit, allow_simulated_grasp_recovery=True
    )
    results = executor.execute(
        (SkillStep("pick", "grasp"), SkillStep("set", "place", depends_on=("pick",)))
    )
    assert [r.status for r in results] == ["SUCCEEDED", "SUCCEEDED"]
    assert [name for name, _ in scene.actions] == ["grasp", "recover", "place"]
    assert executor.ledger.completed_resubmissions == 0


def test_repairs_observed_missing_ancestor_and_preserves_irreversible_commit() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="commit", postconditions=("committed",), irreversible=True)
    def commit(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="commit", kind="hold", effects=("committed",)),)

    @skill(name="prepare", postconditions=("ready",))
    def prepare(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="prepare", kind="hold", effects=("ready",)),)

    @skill(name="unrelated", postconditions=("present",))
    def unrelated(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="unrelated", kind="hold", effects=("present",)),)

    @skill(
        name="finish", preconditions=("ready",), postconditions=("completed",), requires_hitl=True
    )
    def finish(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="finish", kind="hold", effects=("completed",)),)

    for implementation in (commit, prepare, unrelated, finish):
        registry.register(implementation)
    events: list[tuple[str, dict[str, Any]]] = []
    executor = SkillDAGExecutor(
        registry, scene.context, scene.dispatch, emit=lambda name, data: events.append((name, data))
    )
    results = executor.execute(
        (
            SkillStep("commit", "commit"),
            SkillStep("prepare", "prepare", depends_on=("commit",)),
            SkillStep("other", "unrelated", depends_on=("commit",)),
            SkillStep("finish", "finish", depends_on=("prepare", "other")),
        )
    )

    assert all(result.status == "SUCCEEDED" for result in results)
    assert scene.actions == [
        ("commit", False),
        ("prepare", False),
        ("unrelated", False),
        ("finish", True),
        ("prepare", False),
        ("finish", True),
    ]
    assert executor.local_recoveries == 1
    assert executor.completed_resubmissions == 0
    assert executor.ledger.summary()["preserved_steps"] == ["commit", "other"]
    recovery = next(data for name, data in events if name == "g4_recovery")
    assert recovery["steps_to_run"] == ["prepare", "finish"]


def test_stops_when_irreversible_ancestor_effect_is_missing() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="commit", postconditions=("ready",), irreversible=True)
    def commit(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="prepare", kind="hold", effects=("ready",)),)

    @skill(name="finish", preconditions=("ready",), requires_hitl=True)
    def finish(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="finish", kind="hold"),)

    registry.register(commit)
    registry.register(finish)
    executor = SkillDAGExecutor(registry, scene.context, scene.dispatch)
    results = executor.execute(
        (SkillStep("first", "commit"), SkillStep("second", "finish", depends_on=("first",)))
    )
    assert results[-1].status == "NEEDS_RECOVERY"
    assert scene.actions == [("prepare", False), ("finish", True)]
    assert executor.local_recoveries == executor.completed_resubmissions == 0


def test_timeout_discards_generator_outputs_before_any_dispatch() -> None:
    scene = Scene()
    registry = SkillRegistry()
    unblock = Event()
    finalized = Event()

    @skill(name="slow", timeout_s=0.03)
    def slow(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        try:
            yield ActionPayload(action_id="early", kind="hold")
            unblock.wait(3)
            yield ActionPayload(action_id="late", kind="hold")
        finally:
            finalized.set()

    registry.register(slow)
    executor = SkillDAGExecutor(registry, scene.context, scene.dispatch)
    started = monotonic()
    try:
        (result,) = executor.execute((SkillStep("slow", "slow"),))
        assert monotonic() - started < 1
        assert result.status == "FAILED"
        assert result.metadata["reason"] == "SKILL_TIMEOUT"
    finally:
        unblock.set()
    assert finalized.wait(1)
    assert scene.actions == []


@pytest.mark.parametrize(
    "safety_violation, physics_steps, expected",
    [
        (False, 0, 3),
        (False, 1, 1),
        (True, 0, 1),
    ],
)
def test_retries_only_confirmed_nonexecution_with_same_hitl_requirement(
    safety_violation: bool, physics_steps: int, expected: int
) -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="guarded", requires_hitl=True)
    def guarded(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="attempt", kind="hold"),)

    def dispatch(
        action: ActionPayload, observation: ObservationPayload, requires_hitl: bool
    ) -> StepFeedback:
        scene.actions.append((action.action_id, requires_hitl))
        return StepFeedback(
            accepted=False,
            safety_violation=safety_violation,
            physics_steps=physics_steps,
            sim_time_s=observation.sim_time_s,
        )

    registry.register(guarded)
    executor = SkillDAGExecutor(registry, scene.context, dispatch, max_retries=2)
    executor.execute((SkillStep("guarded", "guarded"),))
    assert scene.actions == [("attempt", True)] * expected
    assert executor.local_recoveries == expected - 1


def test_does_not_repeat_partially_emitted_irreversible_skill() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="partial", postconditions=("done",), irreversible=True)
    def partial(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (
            ActionPayload(action_id="prepare", kind="hold"),
            ActionPayload(action_id="finish", kind="hold"),
        )

    def dispatch(
        action: ActionPayload, observation: ObservationPayload, requires_hitl: bool
    ) -> StepFeedback:
        scene.actions.append((action.action_id, requires_hitl))
        return StepFeedback(accepted=action.action_id == "prepare", sim_time_s=0)

    registry.register(partial)
    executor = SkillDAGExecutor(registry, scene.context, dispatch)
    executor.execute((SkillStep("partial", "partial"),))
    assert scene.actions == [("prepare", False), ("finish", False)]
    assert executor.completed_resubmissions == 0


def test_toolkit_restricts_skill_to_readonly_tools() -> None:
    scene = Scene()
    registry = SkillRegistry()
    toolkit = Toolkit()
    called: list[str] = []

    def write(arguments: dict[str, Any]) -> ToolResult:
        called.append("write")
        return ToolResult(ok=True, content="written")

    def read(arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True, content="observed")

    toolkit.register(name="write", description="", input_schema={}, handler=write)
    toolkit.register(name="read", description="", input_schema={}, handler=read, readonly_tool=True)

    @skill(name="read")
    def inspect(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        assert context.toolkit is not None
        assert context.toolkit.execute_tool("read").ok
        assert not context.toolkit.execute_tool("write").ok
        return ()

    def context() -> SkillContext:
        fresh = scene.context()
        return SkillContext(fresh.world_state, fresh.observation, toolkit)

    registry.register(inspect)
    (result,) = SkillDAGExecutor(registry, context, scene.dispatch).execute(
        (SkillStep("read", "read"),)
    )
    assert result.status == "SUCCEEDED"
    assert called == []


def test_rejects_invalid_dag_before_dispatch() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="hold")
    def hold(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="hold", kind="hold"),)

    registry.register(hold)
    executor = SkillDAGExecutor(registry, scene.context, scene.dispatch)
    with pytest.raises(ValueError, match="cycle"):
        executor.execute(
            (SkillStep("a", "hold", depends_on=("b",)), SkillStep("b", "hold", depends_on=("a",)))
        )
    assert scene.actions == []


@pytest.mark.parametrize(
    "code, details",
    [
        ("HITL_REJECTED", {}),
        ("HITL_TIMEOUT", {}),
        ("ESTOPPED", {}),
        ("CUSTOM_GUARD", {"recovery_allowed": False}),
    ],
)
def test_does_not_retry_when_dispatch_forbids_recovery(code: str, details: dict[str, Any]) -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="guarded", requires_hitl=True)
    def guarded(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="attempt", kind="hold"),)

    def dispatch(
        action: ActionPayload, observation: ObservationPayload, requires_hitl: bool
    ) -> StepFeedback:
        scene.actions.append((action.action_id, requires_hitl))
        return StepFeedback(
            accepted=False, error_code=code, details=details, sim_time_s=observation.sim_time_s
        )

    registry.register(guarded)
    executor = SkillDAGExecutor(registry, scene.context, dispatch)
    (result,) = executor.execute((SkillStep("guarded", "guarded"),))
    assert result.status == "BLOCKED"
    assert scene.actions == [("attempt", True)]
    assert executor.local_recoveries == 0


def test_does_not_commit_postconditions_from_dispatch_acknowledgement() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="verify", postconditions=("effect",))
    def produce(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="attempt", kind="hold"),)

    def acknowledge(
        action: ActionPayload, observation: ObservationPayload, requires_hitl: bool
    ) -> StepFeedback:
        unverified = observation.model_copy(update={"active_effects": {"effect": True}})
        return StepFeedback(
            accepted=True, observation=unverified, sim_time_s=observation.sim_time_s
        )

    registry.register(produce)
    executor = SkillDAGExecutor(registry, scene.context, acknowledge, max_retries=0)
    (result,) = executor.execute((SkillStep("verify", "verify"),))
    assert result.status == "NEEDS_RECOVERY"
    assert result.verified_postconditions == ()
    assert executor.ledger.summary()["committed_steps"] == {}


def test_uses_declared_fallback_if_committed_effect_cannot_be_repeated() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="commit", postconditions=("ready",), irreversible=True)
    def commit(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="commit", kind="hold", effects=("ready",)),)

    @skill(name="recover", postconditions=("ready",))
    def recover(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        assert inputs == {"object": "cube"}
        return (ActionPayload(action_id="recover", kind="hold", effects=("ready",)),)

    @skill(
        name="finish",
        preconditions=("ready",),
        postconditions=("completed",),
        requires_hitl=True,
        fallback_skill="recover",
    )
    def finish(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="finish", kind="hold", effects=("completed",)),)

    for implementation in (commit, recover, finish):
        registry.register(implementation)
    executor = SkillDAGExecutor(registry, scene.context, scene.dispatch)
    results = executor.execute(
        (
            SkillStep("commit", "commit"),
            SkillStep("finish", "finish", inputs={"object": "cube"}, depends_on=("commit",)),
        )
    )
    assert [result.status for result in results] == ["SUCCEEDED", "SUCCEEDED"]
    assert scene.actions == [
        ("commit", False),
        ("finish", True),
        ("recover", True),
        ("finish", True),
    ]
    assert executor.local_recoveries == 1
    assert executor.completed_resubmissions == 0
    assert executor.ledger.summary()["preserved_steps"] == ["commit"]


def test_recovery_uses_single_ancestor_when_it_restores_both_predicates() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="both", postconditions=("ready", "aligned"))
    def both(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="both", kind="hold", effects=("ready", "aligned")),)

    @skill(name="one", postconditions=("ready",))
    def one(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="one", kind="hold", effects=("ready",)),)

    @skill(name="finish", preconditions=("ready", "aligned"), requires_hitl=True)
    def finish(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="finish", kind="hold"),)

    def dispatch(
        action: ActionPayload, observation: ObservationPayload, requires_hitl: bool
    ) -> StepFeedback:
        feedback = scene.dispatch(action, observation, requires_hitl)
        if not feedback.accepted:
            scene.predicates["aligned"] = False
        return feedback

    for implementation in (both, one, finish):
        registry.register(implementation)
    executor = SkillDAGExecutor(registry, scene.context, dispatch)
    results = executor.execute(
        (
            SkillStep("both", "both"),
            SkillStep("one", "one", depends_on=("both",)),
            SkillStep("finish", "finish", depends_on=("one",)),
        )
    )
    assert all(result.status == "SUCCEEDED" for result in results)
    assert [action for action, _ in scene.actions] == ["both", "one", "finish", "both", "finish"]


def test_revalidates_actions_created_with_a_model_copy() -> None:
    scene = Scene()
    registry = SkillRegistry()

    @skill(name="invalid")
    def invalid(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
        action = ActionPayload(action_id="invalid", kind="hold")
        return (action.model_copy(update={"allowed_error_m": -1.0}),)

    registry.register(invalid)
    executor = SkillDAGExecutor(registry, scene.context, scene.dispatch, max_retries=0)
    (result,) = executor.execute((SkillStep("invalid", "invalid"),))
    assert result.status == "NEEDS_RECOVERY"
    assert result.metadata["reason"] == "SKILL_GENERATION_FAILED"
    assert scene.actions == []
