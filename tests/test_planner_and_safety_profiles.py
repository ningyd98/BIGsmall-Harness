from __future__ import annotations

import pytest

from bigsmall_harness.core.safety import get_safety_limits
from bigsmall_harness.middleware import ActionContext, SafetyShieldMiddleware
from bigsmall_harness.runtime.planners import (
    EdgeFeedbackVerifier,
    _extract_json_dict,
    _normalize_action_dict,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload


def _obs(
    *, tcp: tuple[float, float, float] = (0.0, 0.0, 1.1), holding: bool = False
) -> ObservationPayload:
    return ObservationPayload(
        observation_id="obs-0",
        episode_id="ep-1",
        step_index=0,
        sim_time_s=0.0,
        wall_time_s=0.0,
        clock_domain="SIM_TIME_V1",
        context_hash="ctx-abc",
        tcp_pose=(tcp[0], tcp[1], tcp[2], 0.0, 0.0, 0.0),
        gripper_open=not holding,
        active_effects={
            "gripper_open": not holding,
            "gripper_closed": holding,
            "gripper_holding_contact": holding,
        },
    )


def test_planner_normalizer_strips_rationale_blocks_ttl_spoof_and_enforces_single_step() -> None:
    raw = (
        '```json\n{"kind":"action_chunk",'
        '"chunk":[{"delta_pose":[0.05,0.0,0.0],"gripper":-1.0,"repeats":6}],'
        '"ordinary_ttl_s":999.0,"source_context_hash":"spoofed",'
        '"rationale":"move right"}\n```'
    )
    parsed = _extract_json_dict(raw)
    obs = _obs()

    # Single-step baseline downgrades action_chunk to directional_delta and blocks TTL/hash spoofing
    act_single, rationale = _normalize_action_dict(
        parsed,
        step_index=1,
        observation=obs,
        allow_action_chunk=False,
        default_ordinary_ttl_s=2.5,
    )
    assert act_single.kind == "directional_delta"
    assert act_single.delta_pose == (0.05, 0.0, 0.0)
    assert act_single.ordinary_ttl_s == 2.5
    assert act_single.source_context_hash == "ctx-abc"
    assert rationale == "move right"

    # Chunk-enabled agent preserves action_chunk
    act_chunk, _ = _normalize_action_dict(
        parsed,
        step_index=2,
        observation=obs,
        allow_action_chunk=True,
        default_ordinary_ttl_s=2.5,
    )
    assert act_chunk.kind == "action_chunk"
    assert len(act_chunk.chunk) == 1


def test_libero_safety_profile_allows_tabletop_lift_and_blocks_oversized_chunk_delta() -> None:
    limits = get_safety_limits("libero")
    assert limits.hardware_execution_gate == "LOCKED"
    assert limits.real_motion_dispatch_enabled is False
    assert limits.workspace.z_max == pytest.approx(1.45)

    shield = SafetyShieldMiddleware(limits=limits)
    obs = _obs(tcp=(0.0, 0.0, 1.25))
    ok_act = ActionPayload(action_id="a1", kind="eef_pose", target_pose=(0.1, 0.1, 1.30))
    assert (
        shield.before_action(
            ActionContext(episode_id="ep-1", task_id="t1", observation=obs, action=ok_act)
        ).outcome
        == "ALLOW"
    )

    bad_chunk = ActionPayload(
        action_id="a2",
        kind="action_chunk",
        chunk=({"delta_pose": [0.5, 0.0, 0.0], "gripper": -1.0},),
    )
    assert (
        shield.before_action(
            ActionContext(episode_id="ep-1", task_id="t1", observation=obs, action=bad_chunk)
        ).outcome
        == "REJECT"
    )


def test_edge_feedback_verifier_detects_empty_air_grasp_and_motion() -> None:
    verifier = EdgeFeedbackVerifier()
    prev = _obs(tcp=(0.0, 0.0, 0.92), holding=False)
    after_miss = _obs(tcp=(0.0, 0.0, 0.92), holding=False)
    grasp = ActionPayload(
        action_id="g1",
        kind="skill",
        skill_name="CLOSE_GRIPPER",
        effects=("gripper_holding_contact",),
    )
    verdict = verifier.verify(action=grasp, observation=after_miss, prev_observation=prev)
    assert verdict.edge_request is True
    assert verdict.satisfied is False
    assert "grasp_empty_air_detected" in verdict.summary
