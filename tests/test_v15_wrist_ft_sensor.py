"""Native MuJoCo wrist wrench, observation boundary, and F/T shield tests."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator

import numpy as np
import pytest
from pydantic import ValidationError

from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.middleware.safety_shield import SafetyShieldMiddleware
from bigsmall_harness.perception import WorldState
from bigsmall_harness.perception.multi_object_rgbd import MultiObjectPerception
from bigsmall_harness.policies.base import PolicyRequest
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")

from bigsmall_harness.envs.generalized_mujoco.observation import build_observation  # noqa: E402
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime  # noqa: E402
from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene  # noqa: E402

SEED = 2026128100
ZERO_WRENCH = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _observation(**inputs: object) -> ObservationPayload:
    return ObservationPayload.model_validate(
        {
            "observation_id": "wrist-observation",
            "episode_id": "wrist-episode",
            "step_index": 0,
            "sim_time_s": 0.0,
            "wall_time_s": 0.0,
            "context_hash": "ft",
            **inputs,
        }
    )


def _action_context(observation: ObservationPayload, action: ActionPayload) -> ActionContext:
    return ActionContext(observation.episode_id, "S-F2", observation, action)


@pytest.fixture
def single_runtime() -> Iterator[SceneRuntime]:
    runtime = SceneRuntime(build_scene("S-A1", SEED), width=160, height=120)
    try:
        yield runtime
    finally:
        runtime.close()


@pytest.mark.parametrize("scene_id", ["S-A1", "S-D1"])
def test_wrist_force_and_torque_are_native_site_sensors(scene_id: str) -> None:
    scene = build_scene(scene_id, SEED)
    for arm, site_id in scene.arm_sites.items():
        prefix = "" if arm == "single" else f"{arm}_"
        for component, sensor_type in (
            ("force", mujoco.mjtSensor.mjSENS_FORCE),
            ("torque", mujoco.mjtSensor.mjSENS_TORQUE),
        ):
            sensor = scene.model.sensor(f"{prefix}wrist_{component}")
            assert int(sensor.type[0]) == sensor_type
            assert int(sensor.objid[0]) == site_id
            assert int(sensor.dim[0]) == 3


def test_reset_tare_excludes_settling_and_limits_stationary_drift(
    single_runtime: SceneRuntime,
) -> None:
    assert single_runtime.wrist_wrench() == ZERO_WRENCH
    assert single_runtime.telemetry().get("peak_wrist_force_n") == 0.0
    assert single_runtime.telemetry().get("peak_wrist_torque_nm") == 0.0

    single_runtime.wait(0.75)

    assert math.hypot(*single_runtime.wrist_wrench()[:3]) < 0.5
    assert 0.0 < single_runtime.telemetry()["peak_wrist_force_n"] < 0.5
    assert single_runtime.telemetry()["peak_wrist_torque_nm"] < 0.2


def test_single_step_wrench_impulse_survives_low_pass_and_is_counted(
    single_runtime: SceneRuntime,
) -> None:
    runtime = single_runtime
    runtime.wait(0.2)
    runtime.tare_wrist_sensors()
    start = runtime.telemetry()["mj_step_count"]
    hand_id = runtime.model.body("hand").id
    runtime.data.xfrc_applied[hand_id] = (0.0, 0.0, 150.0, 0.0, 15.0, 0.0)
    try:
        count = runtime.step_physics(12, stop_when=lambda: runtime.wrist_norms()[0] > 18.0)
    finally:
        runtime.data.xfrc_applied[hand_id] = 0.0
    force_n, torque_nm = runtime.wrist_norms()
    filtered_force_n, _ = runtime.wrist_norms(filtered=True)
    orientation = runtime.data.site_xmat[runtime.built.arm_sites["single"]].reshape(3, 3)

    assert count == 1
    assert runtime.telemetry()["mj_step_count"] == start + 1
    assert 0.0 < filtered_force_n < force_n
    assert force_n > 18.0
    assert torque_nm > 3.5
    assert (orientation @ np.asarray(runtime.wrist_wrench()[:3]))[2] > 0.0
    assert runtime.telemetry()["peak_wrist_force_n"] == pytest.approx(force_n)
    assert runtime.telemetry()["peak_wrist_torque_nm"] == pytest.approx(torque_nm)

    runtime.wait(0.75)

    assert runtime.wrist_norms()[0] < 0.5
    assert runtime.telemetry()["peak_wrist_force_n"] >= force_n


def test_both_wrist_wrenches_survive_policy_input_sanitization() -> None:
    runtime = SceneRuntime(build_scene("S-D1", SEED), width=160, height=120)
    try:
        runtime.data.xfrc_applied[runtime.model.body("right_hand").id, 2] = 10.0
        runtime.step_physics()
        observation = build_observation(
            runtime,
            MultiObjectPerception(),
            episode_id="dual-ft",
            step_index=0,
            sim_time_s=0.005,
            wall_time_s=0.0,
            context_hash="paired",
            instruction="Sort the blocks",
            camera_ids=[],
        )
        assert observation.wrist_wrench_nm == runtime.wrist_wrench("left")
        assert observation.secondary_wrist_wrench_nm == runtime.wrist_wrench("right")
        assert observation.wrist_wrench_nm != observation.secondary_wrist_wrench_nm
    finally:
        runtime.close()

    assert "wrist_ft" in observation.available_sensors
    assert observation.metadata
    request = PolicyRequest(
        observation=observation,
        world_state=WorldState(
            state_id="paired",
            clock_domain=observation.clock_domain,
            timestamp_s=observation.sim_time_s,
            observation_id=observation.observation_id,
        ),
        task_text="Sort the blocks",
    )
    restored = PolicyRequest.model_validate_json(request.model_dump_json())
    assert restored.observation.metadata == {}
    assert restored.observation.wrist_wrench_nm == observation.wrist_wrench_nm
    assert restored.observation.secondary_wrist_wrench_nm == observation.secondary_wrist_wrench_nm


def test_legacy_observation_can_omit_wrist_sensors() -> None:
    observation = _observation()
    assert observation.wrist_wrench_nm is None
    assert observation.secondary_wrist_wrench_nm is None


@pytest.mark.parametrize(
    ("field", "wrench"),
    [
        ("wrist_wrench_nm", (1.0, 2.0, 3.0)),
        ("wrist_wrench_nm", (math.nan, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ("secondary_wrist_wrench_nm", (0.0, 0.0, 0.0, 0.0, math.inf, 0.0)),
    ],
)
def test_wrist_observation_rejects_malformed_values(field: str, wrench: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError) as error:
        _observation(**{field: wrench})
    assert error.value.errors()[0]["type"] != "extra_forbidden"


@pytest.mark.parametrize(
    ("sensor_values", "reason"),
    [
        ({"wrist_wrench_nm": (13.0, 13.0, 0.0, 0.0, 0.0, 0.0)}, "FORCE_LIMIT_EXCEEDED"),
        (
            {"secondary_wrist_wrench_nm": (0.0, 0.0, 0.0, 2.6, 2.6, 0.0)},
            "TORQUE_LIMIT_EXCEEDED",
        ),
    ],
)
def test_middleware_gates_wrist_norms_on_either_arm(
    sensor_values: dict[str, tuple[float, ...]],
    reason: str,
) -> None:
    shield = SafetyShieldMiddleware()
    observation = _observation(**sensor_values)
    move = ActionPayload(action_id="move", kind="eef_pose", target_pose=(0.3, 0.0, 0.4))

    decision = shield.before_action(_action_context(observation, move))
    assert decision.outcome == "REJECT"
    assert decision.reasons == (reason,)
    assert shield.ft_shield_blocks == shield.blocks == 1

    ablated = SafetyShieldMiddleware(enable_ft_shield=False)
    assert ablated.before_action(_action_context(observation, move)).outcome == "ALLOW"
    assert ablated.ft_shield_blocks == ablated.blocks == 0


def test_ft_ablation_preserves_kinematic_and_bypass_guards() -> None:
    shield = SafetyShieldMiddleware(enable_ft_shield=False)
    observation = _observation(wrist_wrench_nm=(21.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    unsafe = ActionPayload(action_id="outside", kind="eef_pose", target_pose=(1.0, 0.0, 0.4))
    bypass = ActionPayload(
        action_id="bypass",
        kind="action_chunk",
        chunk=({"force_execute": True},),
    )
    stop = ActionPayload(action_id="stop", kind="stop")
    assert shield.before_action(_action_context(observation, unsafe)).reasons == (
        "WORKSPACE_BOUND_EXCEEDED",
    )
    assert shield.before_action(_action_context(observation, bypass)).reasons == (
        "SAFETY_BYPASS_REJECTED:force_execute",
    )
    assert shield.before_action(_action_context(observation, stop)).outcome == "ALLOW"
    assert shield.ft_shield_blocks == 0
    assert shield.blocks == 2


def test_visual_spill_guard_blocks_continued_pour_and_allows_righting() -> None:
    shield = SafetyShieldMiddleware(enable_ft_shield=False)
    observation = _observation(online_spill_ratio=0.151)
    pour = ActionPayload(action_id="pour", kind="skill", skill_name="POUR_LIQUID")
    right = ActionPayload(action_id="right", kind="skill", skill_name="RETURN_VESSEL")

    assert shield.before_action(_action_context(observation, pour)).reasons == (
        "SPILL_LIMIT_EXCEEDED",
    )
    assert shield.before_action(_action_context(observation, right)).outcome == "ALLOW"
    assert shield.blocks == 1
    assert shield.ft_shield_blocks == 0
