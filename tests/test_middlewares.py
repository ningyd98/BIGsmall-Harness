from __future__ import annotations

from pathlib import Path

import pytest

from bigsmall_harness.core.network import NetworkSchedule
from bigsmall_harness.core.recovery import ActionNode
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.middleware import (
    ActionContext,
    CloudEdgeSchedulerMiddleware,
    ConsistencyGateMiddleware,
    EffectRecoveryMiddleware,
    MiddlewarePipeline,
    SafetyShieldMiddleware,
    WorldClockMiddleware,
)
from bigsmall_harness.protocols import InProcessBenchmarkClient
from bigsmall_harness.runtime import (
    AgentRunConfig,
    ContextEngine,
    EmbodiedAgent,
    ScriptedPickPlacePlanner,
    TurnRecord,
)
from bigsmall_harness.schemas import (
    ActionPayload,
    ObservationPayload,
    ProvenanceRecord,
)


def _make_obs(
    *,
    sim_time_s: float = 0.0,
    context_hash: str = "ctx-1",
    estop: bool = False,
    active_effects: dict[str, bool] | None = None,
) -> ObservationPayload:
    return ObservationPayload(
        observation_id=f"obs-{sim_time_s}",
        episode_id="ep-1",
        step_index=0,
        sim_time_s=sim_time_s,
        wall_time_s=0.0,
        clock_domain="SIM_TIME_V1",
        context_hash=context_hash,
        estop_engaged=estop,
        active_effects=active_effects or {},
    )


def test_world_clock_forbids_sim_time_on_real_robot_and_advances_hold() -> None:
    with pytest.raises(ValueError, match="SIM_TIME_V1"):
        WorldClockMiddleware(clock_domain="SIM_TIME_V1", is_real_robot=True)

    client = InProcessBenchmarkClient(FakeManipulationAdapter(target_drift_m_s=0.02))
    client.start_episode(task_id="fake_pick_place", seed=0, episode_id="ep-wc")
    wc = WorldClockMiddleware(
        clock_domain="SIM_TIME_V1",
        network_schedule=NetworkSchedule(schedule_id="n1", rtt_ms=200.0, seed=7),
    )
    accounting, refreshed = wc.advance_for_remote_call(
        client,
        episode_id="ep-wc",
        sent_bytes=2000,
        received_bytes=1000,
        inference_wall_s=0.5,
    )
    assert accounting.dropped is False
    assert accounting.total_hold_s > 0.6
    assert refreshed is not None
    assert refreshed.sim_time_s == pytest.approx(accounting.total_hold_s, abs=1e-4)


def test_consistency_gate_full_rejects_motion_while_b3_accepts() -> None:
    src = _make_obs(sim_time_s=0.0, context_hash="ctx-1")
    now = _make_obs(sim_time_s=0.5, context_hash="ctx-1")
    action = ActionPayload(
        action_id="a1",
        kind="eef_pose",
        target_pose=(0.4, 0.0, 0.1),
        expected_duration_s=1.0,
        allowed_error_m=0.012,
        ordinary_ttl_s=2.0,
        source_context_hash="ctx-1",
    )
    ctx_full = ActionContext(
        episode_id="ep-1",
        task_id="t1",
        observation=now,
        source_observation=src,
        action=action,
        geometric_error_bound_m=0.0021,
        motion_bound_m_s=0.02,
    )
    gate_full = ConsistencyGateMiddleware(mode="full")
    d_full = gate_full.before_action(ctx_full)
    assert d_full.outcome == "REJECT"
    assert gate_full.rejections == 1

    gate_b3 = ConsistencyGateMiddleware(mode="b3")
    d_b3 = gate_b3.before_action(ctx_full)
    assert d_b3.outcome == "ALLOW"


def test_effect_recovery_blocks_irreversible_resubmission_and_plans_local_repair() -> None:
    s1 = ActionNode("s1", "PLACE", True, (), ("stage1_done",), ())
    s2 = ActionNode("s2", "APPROACH", False, ("stage1_done",), ("at_stage2",), ("s1",))
    mw = EffectRecoveryMiddleware(task_nodes=(s1, s2))

    obs_done = _make_obs(sim_time_s=1.0, active_effects={"stage1_done": True})
    act_s1 = ActionPayload(
        action_id="a1",
        kind="skill",
        step_id="s1",
        skill_name="PLACE",
        irreversible=True,
        effects=("stage1_done",),
    )
    ctx = ActionContext(episode_id="ep-1", task_id="t1", observation=obs_done, action=act_s1)
    from bigsmall_harness.schemas import StepFeedback

    after = mw.after_step(
        ctx,
        StepFeedback(accepted=True, sim_time_s=1.0, observation=obs_done),
    )
    assert after.outcome == "ALLOW"
    assert mw.completed_resubmissions == 0

    resubmit = mw.before_action(ctx)
    assert resubmit.outcome == "REJECT"
    assert mw.completed_resubmissions == 1

    plan = mw.plan_recovery(
        broken_effects=("at_stage2",),
        retries_used=0,
        now_sim_s=2.0,
        recovery_deadline_sim_s=30.0,
    )
    assert plan is not None
    assert plan.mode == "LOCAL_BOUNDED"
    assert plan.steps_to_run == ("s2",)
    assert "s1" in plan.preserved_steps


def test_safety_shield_rejects_out_of_workspace_and_bypass() -> None:
    shield = SafetyShieldMiddleware()
    obs = _make_obs()
    bad_pose = ActionPayload(action_id="a1", kind="eef_pose", target_pose=(5.0, 0.0, 0.2))
    res = shield.before_action(
        ActionContext(episode_id="ep-1", task_id="t1", observation=obs, action=bad_pose)
    )
    assert res.outcome == "REJECT"

    bypass = ActionPayload(
        action_id="a2", kind="skill", skill_name="HOME", params={"disable_safety": True}
    )
    res2 = shield.before_action(
        ActionContext(episode_id="ep-1", task_id="t1", observation=obs, action=bypass)
    )
    assert res2.outcome == "SAFE_STOP"


def test_context_engine_rolling_compression_and_embodied_agent_full_episode(tmp_path: Path) -> None:
    engine = ContextEngine(keep_recent_turns=2, compression_enabled=True)
    for i in range(5):
        engine.append(TurnRecord(i, i * 0.5, f"act-{i}", f"fb-{i}", True))
    hist = engine.render_prompt_history()
    assert hist["compressed_turn_count"] == 3
    assert len(hist["recent_turns"]) == 2
    assert engine.compressions_performed == 3

    client = InProcessBenchmarkClient(FakeManipulationAdapter())
    manifest = client.manifest()
    pipeline = MiddlewarePipeline(
        (
            WorldClockMiddleware(clock_domain="SIM_TIME_V1"),
            CloudEdgeSchedulerMiddleware(mode="ETEAC", max_cloud_calls=5),
            ConsistencyGateMiddleware(mode="full"),
            EffectRecoveryMiddleware(),
            SafetyShieldMiddleware(),
        )
    )
    agent = EmbodiedAgent(
        planner=ScriptedPickPlacePlanner(),
        pipeline=pipeline,
        config=AgentRunConfig(agent_id="scripted-test", max_turns=10),
    )
    prov = ProvenanceRecord(
        benchmark=manifest.benchmark,
        manifest_sha256=manifest.canonical_sha256(),
        agent_id="scripted-test",
        agent_config_sha256="0" * 64,
        clock_domain="SIM_TIME_V1",
        transport="inprocess",
        safety_profile="default",
    )
    result = agent.run_episode(
        client=client,
        run_id="run-1",
        case_id="case-0",
        task_id="fake_pick_place",
        seed=2,
        instruction="pick and place",
        provenance=prov,
        trace_dir=tmp_path / "trace",
    )
    assert result.physical_success is True
    assert result.status == "COMPLETED"
    assert result.safety_violation is False
    assert result.completed_resubmissions == 0
    assert result.trace_path is not None
    assert Path(result.trace_path).is_file()


def test_chunk_cannot_cross_workspace_after_multiple_small_deltas() -> None:
    from bigsmall_harness.middleware import ActionContext, SafetyShieldMiddleware
    from bigsmall_harness.schemas import ActionPayload, ObservationPayload

    obs = ObservationPayload(
        observation_id="obs",
        episode_id="e",
        step_index=0,
        sim_time_s=0,
        wall_time_s=0,
        context_hash="hash",
        tcp_pose=(0.77, 0, 0.3, 0, 0, 0),
    )
    action = ActionPayload(
        action_id="chunk",
        kind="action_chunk",
        chunk=({"delta_pose": [0.02, 0, 0]}, {"delta_pose": [0.02, 0, 0]}),
    )
    verdict = SafetyShieldMiddleware().before_action(ActionContext("e", "t", obs, action))
    assert verdict.outcome == "REJECT"
    assert verdict.reasons == ("WORKSPACE_BOUND_EXCEEDED",)

    conflicting = ActionPayload(
        action_id="unsafe-target",
        kind="eef_pose",
        target_pose=(0.9, 0, 0.3),
        delta_pose=(-0.2, 0, 0),
    )
    assert (
        SafetyShieldMiddleware().before_action(ActionContext("e", "t", obs, conflicting)).outcome
        == "REJECT"
    )


def test_realtime_g3_rejects_stale_frame_even_if_sensor_repeats_it() -> None:
    from datetime import UTC, datetime, timedelta

    from bigsmall_harness.middleware import ActionContext, ConsistencyGateMiddleware
    from bigsmall_harness.schemas import ActionPayload, ObservationPayload

    obs = ObservationPayload(
        observation_id="obs",
        episode_id="e",
        step_index=0,
        sim_time_s=0,
        wall_time_s=0,
        context_hash="hash",
        clock_domain="MONO_REALTIME_V1",
        captured_at=datetime.now(UTC) - timedelta(seconds=60),
    )
    action = ActionPayload(action_id="stale", kind="directional_delta", delta_pose=(0.01, 0, 0))
    verdict = ConsistencyGateMiddleware().before_action(
        ActionContext("e", "t", obs, action, source_observation=obs)
    )
    assert verdict.outcome == "REJECT"
