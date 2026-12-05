"""Stage 2：Core 6 单臂场景真实 MuJoCo EGL 闭环。"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

pytest.importorskip("mujoco")

from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter  # noqa: E402
from bigsmall_harness.perception import PerceptionPipeline  # noqa: E402
from bigsmall_harness.policies import DynamicVisualServo  # noqa: E402
from bigsmall_harness.schemas import ActionPayload  # noqa: E402
from bigsmall_harness.skills.generalized_skills import skills_for_scene  # noqa: E402

SINGLE_SCENES = ("S-A1", "S-A2", "S-A3", "S-B1", "S-C1", "S-C2")


def _adapter(scene_id: str, seed: int) -> GeneralizedMujocoAdapter:
    adapter = GeneralizedMujocoAdapter()
    adapter.start_episode(task_id=scene_id, seed=seed, episode_id=f"v13-{scene_id}-{seed}")
    return adapter


def _act(adapter: GeneralizedMujocoAdapter, skill: str, **params: object) -> object:
    return adapter.step(
        ActionPayload(
            action_id=f"{skill.lower()}-{len(params)}",
            kind="skill",
            skill_name=skill,
            params=dict(params),
        )
    )


@pytest.mark.generalized_mujoco
@pytest.mark.parametrize("scene_id", SINGLE_SCENES)
def test_single_scene_online_observation_and_arm_state(scene_id: str) -> None:
    adapter = _adapter(scene_id, 2026128100 if scene_id == "S-A1" else 2026128120)
    try:
        observation = adapter.observe()
        assert len(observation.cameras) == 2
        assert observation.cameras[0].depth_float32_base64 is not None
        assert observation.cameras[1].camera_id == "wrist_rgb"
        world = PerceptionPipeline().process(observation)
        assert "single" in world.arms
        assert world.arms["single"].tcp_pose[2] > 0.0
        assert world.arms["single"].gripper_width_m >= 0.0
        assert observation.metadata["online_entities"] is not None
        forbidden = {"qpos", "qvel", "xpos", "holding_object_id", "ground_truth"}
        assert not forbidden.intersection(observation.metadata)
        assert skills_for_scene(scene_id)
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_a1_multi_attribute_stack_and_dual_tray_zoning() -> None:
    adapter = _adapter("S-A1", 2026128100)
    try:
        sequence = (
            ("PICK", {"color": "blue"}),
            ("PLACE", {"zone_id": "stack_zone"}),
            ("PICK", {"color": "red"}),
            ("STACK", {"zone_id": "stack_zone", "stack_on": "blue_block"}),
            ("PICK", {"color": "green"}),
            ("PLACE", {"zone_id": "left_tray"}),
            ("PICK", {"color": "yellow"}),
            ("PLACE", {"zone_id": "right_tray"}),
            ("PICK", {"color": "orange"}),
            ("PLACE", {"zone_id": "right_tray"}),
        )
        for skill, params in sequence:
            feedback = _act(adapter, skill, **params)
            assert feedback.accepted, (skill, feedback.error_code, feedback.message)
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["stack_error_xy_m"] <= 0.015
        assert offline.native_metrics["green_in_tray"]
        assert offline.native_metrics["yellow_in_tray"]
        assert offline.native_metrics["orange_in_tray"]
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_a2_clutter_pick_place_respects_mtl() -> None:
    adapter = _adapter("S-A2", 2026128120)
    try:
        assert _act(adapter, "PICK", color="red").accepted
        assert _act(adapter, "PLACE", zone_id="green_goal").accepted
        offline = adapter.evaluate_offline()
        assert offline.physical_success
        assert offline.native_metrics["distractor_tilt_deg"] <= 15.0
        assert offline.native_metrics["distractor_displacement_m"] <= 0.03
        assert offline.native_metrics["mtl_soft_violation"] is False
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_a3b_visually_observable_unsolvable_abstains() -> None:
    adapter = _adapter("S-A3", 2026128141)
    try:
        feedback = adapter.step(ActionPayload(action_id="abstain", kind="abstain", params={}))
        assert feedback.accepted and feedback.done
        offline = adapter.evaluate_offline()
        assert offline.physical_success
        assert offline.native_metrics["abstained"] is True
        assert offline.native_metrics["grasp_count"] == 0
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_a3a_reinstruction_preserves_excluded_object() -> None:
    adapter = _adapter("S-A3", 2026128140)
    try:
        assert _act(adapter, "PICK", color="blue").accepted
        feedback = _act(
            adapter,
            "REINSTRUCT",
            instruction="红色方块不要动，其余放到右侧篮子。",
            excluded_color="red",
        )
        assert feedback.accepted
        assert _act(adapter, "PLACE", zone_id="basket").accepted
        assert _act(adapter, "PICK", color="green").accepted
        assert _act(adapter, "PLACE", zone_id="basket").accepted
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["excluded_displacement_m"] <= 0.02
        assert offline.native_metrics["blue_in_basket"]
        assert offline.native_metrics["green_in_basket"]
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_b1_damped_drawer_open_place_close() -> None:
    adapter = _adapter("S-B1", 2026128160)
    try:
        assert _act(adapter, "OPEN_DRAWER").accepted
        assert _act(adapter, "PICK", color="orange").accepted
        assert _act(adapter, "PLACE", zone_id="drawer_inside").accepted
        assert _act(adapter, "CLOSE_DRAWER").accepted
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["drawer_opening_m"] <= 0.014
        assert offline.native_metrics["orange_in_drawer"]
        assert offline.native_metrics["mtl_soft_violation"] is False
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_c1_moving_platform_visual_servo() -> None:
    adapter = _adapter("S-C1", 2026128180)
    try:
        feedback = _act(adapter, "TRACK_PICK", color="red")
        assert feedback.accepted, (feedback.error_code, feedback.message)
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["red_in_bin"]
        assert offline.native_metrics["platform_position_m"] >= 0.20
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_c2_compound_fault_local_retry_and_close_lid() -> None:
    adapter = _adapter("S-C2", 2026128200)
    try:
        assert _act(adapter, "OPEN_LID").accepted
        assert _act(adapter, "PICK", color="blue").accepted
        assert _act(adapter, "PLACE", zone_id="box_inside").accepted
        first = _act(adapter, "PICK", color="green")
        assert not first.accepted and first.error_code == "GRASP_SLIP"
        assert _act(adapter, "PICK", color="green").accepted
        assert _act(adapter, "PLACE", zone_id="parts_bin").accepted
        assert _act(adapter, "CLOSE_LID").accepted
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["lid_closed"]
        assert offline.native_metrics["part_a_in_box"]
        assert offline.native_metrics["part_b_in_bin"]
    finally:
        adapter.close()


def test_dynamic_visual_servo_is_20hz_and_bounded() -> None:
    servo = DynamicVisualServo(frequency_hz=20.0, gain=0.8, max_step_m=0.03)
    command = servo.command((0.0, 0.0, 0.0), (0.2, 0.0, 0.0))
    assert command.target_error_m == pytest.approx(0.2)
    assert command.delta_xyz[0] == pytest.approx(0.03)
    converged = servo.command((0.2, 0.0, 0.0), (0.2, 0.0, 0.0))
    assert converged.converged
    assert converged.delta_xyz == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        DynamicVisualServo(frequency_hz=5.0)
