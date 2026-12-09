from datetime import UTC, datetime

from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import FastPolicy, PolicyStepOutput
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.skills.vla_backend import VLASkillBackend


def obs() -> ObservationPayload:
    return ObservationPayload(
        observation_id="o1",
        episode_id="e1",
        step_index=0,
        sim_time_s=1.0,
        wall_time_s=1.0,
        context_hash="h1",
        captured_at=datetime.now(UTC),
        active_effects={},
    )


def world(observation: ObservationPayload) -> WorldState:
    return WorldState(
        state_id="s1",
        observation_id=observation.observation_id,
        clock_domain=observation.clock_domain,
        timestamp_s=observation.sim_time_s,
        proprio={},
        entities={},
        predicates={},
    )


class FakePolicy(FastPolicy):
    def __init__(self, output: PolicyStepOutput) -> None:
        self.output = output
        self.calls = 0

    def predict(self, request) -> PolicyStepOutput:  # type: ignore[no-untyped-def]
        self.calls += 1
        return self.output


def action(**kwargs):
    payload = {"action_id": "a", "kind": "directional_delta", "delta_pose": (0.01, 0, 0)}
    payload.update(kwargs)
    return ActionPayload(**payload)


def test_hybrid_accepts_bounded_chunk_and_commits_ledger() -> None:
    policy = FakePolicy(
        PolicyStepOutput(action_chunk=(action(), action(action_id="b")), confidence=0.9)
    )
    backend = VLASkillBackend(policy)
    o = obs()
    result = backend.evaluate(observation=o, world_state=world(o), task_text="pick")
    assert result.g3 == "ACCEPT"
    assert result.g4 == "COMMITTED"
    assert result.shield == "ALLOW"
    assert len(result.accepted_actions) == 2
    assert backend.committed_steps == 2


def test_raw_mode_bypasses_guardrails_for_control() -> None:
    policy = FakePolicy(PolicyStepOutput(action_chunk=(action(),), confidence=0.9))
    backend = VLASkillBackend(policy, mode="raw_vla_openloop")
    o = obs()
    result = backend.evaluate(observation=o, world_state=world(o), task_text="pick")
    assert result.g3 == "BYPASSED"
    assert len(result.accepted_actions) == 1


def test_stale_world_state_rejected() -> None:
    policy = FakePolicy(PolicyStepOutput(action=action(), confidence=0.9))
    backend = VLASkillBackend(policy)
    o = obs()
    w = world(o).model_copy(update={"observation_id": "old"})
    assert backend.evaluate(observation=o, world_state=w, task_text="pick").g3 == "REJECT"


def test_out_of_workspace_and_large_delta_rejected() -> None:
    bad = ActionPayload(
        action_id="bad",
        kind="eef_pose",
        target_pose=(2.0, 0.0, 0.2),
    )
    policy = FakePolicy(PolicyStepOutput(action=bad, confidence=0.9))
    backend = VLASkillBackend(policy)
    o = obs()
    result = backend.evaluate(observation=o, world_state=world(o), task_text="pick")
    assert result.g3 == "REJECT"
    assert "workspace_violation" in result.reasons


def test_low_confidence_defers() -> None:
    policy = FakePolicy(PolicyStepOutput(action=action(), confidence=0.1))
    backend = VLASkillBackend(policy)
    o = obs()
    result = backend.evaluate(observation=o, world_state=world(o), task_text="pick")
    assert result.g3 == "REJECT"
    assert "low_confidence" in result.reasons


def test_action_chunk_bounds_and_g3_trim() -> None:
    chunks = tuple(
        ActionPayload(
            action_id=f"c-{i}",
            kind="action_chunk",
            chunk=({"raw_action": [0.1, -0.1, 0.2, 0.0, 0.0, 0.0, -1.0], "repeats": 1},),
        )
        for i in range(10)
    )
    policy = FakePolicy(PolicyStepOutput(action_chunk=chunks, confidence=0.9))
    backend = VLASkillBackend(policy, max_chunk=10, observation_ttl_s=0.4)
    o = obs()
    res = backend.evaluate(
        observation=o, world_state=world(o), task_text="pick", observation_age_s=0.25
    )
    assert res.g3 == "ACCEPT"
    assert "g3_horizon_trimmed" in res.reasons
    assert len(res.accepted_actions) == 5

    bad_chunk = ActionPayload(
        action_id="bad-c",
        kind="action_chunk",
        chunk=({"raw_action": [9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "repeats": 1},),
    )
    bad_backend = VLASkillBackend(
        FakePolicy(PolicyStepOutput(action_chunk=(bad_chunk,), confidence=0.9))
    )
    bad_res = bad_backend.evaluate(observation=o, world_state=world(o), task_text="pick")
    assert bad_res.g3 == "REJECT"
    assert "raw_action_out_of_bounds" in bad_res.reasons
