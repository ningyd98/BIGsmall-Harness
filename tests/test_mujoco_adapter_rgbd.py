from __future__ import annotations

import base64
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from bigsmall_harness.core.safety import SafetyLimits, WorkspaceBounds
from bigsmall_harness.envs.bigsmall_franka import BigSmallFrankaAdapter
from bigsmall_harness.schemas import (
    ActionPayload,
    CameraFramePayload,
    ObservationPayload,
    StepFeedback,
)


def _camera_frame() -> CameraFramePayload:
    rgb = np.full((32, 32, 3), 115, dtype=np.uint8)
    depth = np.full((32, 32), 1.4, dtype="<f4")
    rgb[8:18, 12:22] = (20, 130, 45)
    depth[8:18, 12:22] = 1.396
    rgb[24:30, 2:10] = (20, 130, 45)
    depth[24:30, 2:10] = 1.0  # Green away from the table is excluded.
    rgb[8:10, 12:22] = (200, 30, 20)  # Part of the goal is occluded.
    image = io.BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    return CameraFramePayload(
        camera_id="overhead_rgbd",
        width=32,
        height=32,
        rgb_png_base64=base64.b64encode(image.getvalue()).decode("ascii"),
        depth_float32_base64=base64.b64encode(depth.tobytes()).decode("ascii"),
        intrinsics=(100.0, 100.0, 16.0, 16.0),
        camera_to_world=(1, 0, 0, 0.35, 0, -1, 0, 0, 0, 0, -1, 1.4, 0, 0, 0, 1),
    )


def test_green_goal_is_back_projected_from_visible_pixels_near_table() -> None:
    from bigsmall_harness.envs.mujoco_rgbd import measure_goal

    goal = measure_goal(_camera_frame())

    assert goal.pixels == 80
    assert goal.center == pytest.approx((0.35698, 0.0349, 0.004), abs=1e-5)
    assert 0.0025 <= goal.geometric_error_bound_m < 0.004


def test_goal_error_bound_comes_from_its_own_depth_support() -> None:
    from bigsmall_harness.envs.mujoco_rgbd import measure_goal, perturb_depth

    frame = _camera_frame()
    assert frame.depth_float32_base64 is not None
    noisy = frame.model_copy(
        update={
            "depth_float32_base64": perturb_depth(
                frame.depth_float32_base64, np.random.default_rng(42), 0.02, 0.1
            )
        }
    )

    assert measure_goal(noisy).geometric_error_bound_m > 0.02


def test_depth_perturbation_is_seeded_and_uncertainty_tracks_observed_quality() -> None:
    from bigsmall_harness.envs.mujoco_rgbd import geometric_error_bound_m, perturb_depth

    clean = _camera_frame().depth_float32_base64
    assert clean is not None
    noisy = perturb_depth(clean, np.random.default_rng(42), 0.03, 0.6)
    assert noisy == perturb_depth(clean, np.random.default_rng(42), 0.03, 0.6)
    assert noisy != clean
    depths = np.frombuffer(base64.b64decode(noisy), "<f4")
    valid = depths[depths > 0]
    fraction = len(valid) / len(depths)
    mad_m = float(np.median(np.abs(valid - np.median(valid))))
    assert 0.35 < fraction < 0.45
    assert mad_m > 0.01
    assert geometric_error_bound_m(400, 1.0, 0.0) == pytest.approx(0.0025)
    assert geometric_error_bound_m(400, fraction, mad_m) > 0.035


def test_workspace_info_contains_sensor_and_safety_metadata_only() -> None:
    info = BigSmallFrankaAdapter().query("workspace_info")

    assert info["cameras"] == ["overhead_rgbd"]
    assert info["calibration_version"]
    assert set(info["workspace_bounds"]) == {"x", "y", "z"}
    assert set(info) == {"cameras", "calibration_version", "workspace_bounds"}


@pytest.mark.parametrize("lift", [False, True])
def test_grasp_feedback_counts_and_labels_executed_stages(
    monkeypatch: pytest.MonkeyPatch, lift: bool
) -> None:
    limits = SafetyLimits(workspace=WorkspaceBounds(y_min=-0.05, y_max=0.05))
    adapter = BigSmallFrankaAdapter(safety_limits=limits.model_dump(mode="json"))
    monkeypatch.setitem(
        sys.modules, "cloud_edge_robot_arm.contracts", SimpleNamespace(Pose=SimpleNamespace)
    )
    backend = SimpleNamespace(total_physics_steps=0)
    backend.get_sim_time = lambda: backend.total_physics_steps / 240
    state = SimpleNamespace(
        tcp_pose=SimpleNamespace(x=0.4, y=0.0, z=0.1),
        gripper_open=True,
        holding_object_id=None,
        estop_engaged=False,
        collision_detected=False,
    )

    def grasp(_object: str) -> SimpleNamespace:
        backend.total_physics_steps += 239
        state.gripper_open = False
        state.holding_object_id = "object"
        return SimpleNamespace(success=True)

    def lose_object(*, height_m: float, resolved_target: object) -> SimpleNamespace:
        assert height_m == 0.12
        assert isinstance(resolved_target, SimpleNamespace)
        assert resolved_target.z == pytest.approx(0.22)
        backend.total_physics_steps += 500
        state.holding_object_id = None
        state.tcp_pose.z = 0.22
        return SimpleNamespace(success=False, error_code="GRASP_LOST")

    def observe() -> ObservationPayload:
        return ObservationPayload(
            observation_id="frame",
            episode_id="episode",
            step_index=1,
            sim_time_s=backend.total_physics_steps / 240,
            wall_time_s=0.0,
            context_hash="context",
            active_effects={"holding_object": state.holding_object_id is not None},
        )

    adapter._capture = SimpleNamespace(_backend=backend)
    adapter._robot = SimpleNamespace(grasp=grasp, get_state=lambda: state, lift=lose_object)
    monkeypatch.setattr(adapter, "observe", observe)

    feedback = adapter.step(
        ActionPayload(action_id="grasp", kind="skill", skill_name="GRASP", params={"lift": lift})
    )

    assert feedback.physics_steps == (739 if lift else 239)
    assert feedback.accepted is not lift
    assert feedback.error_code == ("GRASP_SLIP" if lift else None)
    assert feedback.details.get("compound_motion", False) is lift


@pytest.mark.parametrize(
    "action",
    [
        ActionPayload(
            action_id="approach", kind="skill", skill_name="APPROACH", target_pose=(0.4, 0.06, 0.06)
        ),
        ActionPayload(action_id="grasp", kind="skill", skill_name="GRASP"),
        ActionPayload(action_id="lift", kind="skill", skill_name="LIFT"),
        ActionPayload(
            action_id="place", kind="skill", skill_name="PLACE", target_pose=(0.4, 0.06, 0.05)
        ),
        ActionPayload(action_id="retreat", kind="skill", skill_name="RETREAT"),
        ActionPayload(action_id="home", kind="skill", skill_name="HOME"),
    ],
)
def test_derived_motion_targets_are_checked_before_actuation(
    monkeypatch: pytest.MonkeyPatch, action: ActionPayload
) -> None:
    limits = SafetyLimits(workspace=WorkspaceBounds(z_max=0.1))
    feedback, calls = _run_guarded_action(monkeypatch, action, limits)

    assert feedback.error_code == "WORKSPACE_BOUND_EXCEEDED"
    assert feedback.physics_steps == 0
    assert calls == []


def test_jog_checks_the_native_movement_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    action = ActionPayload(action_id="jog", kind="directional_delta", delta_pose=(0, 0, 0.01))
    limits = SafetyLimits(max_tcp_velocity=0.05)

    feedback, calls = _run_guarded_action(monkeypatch, action, limits)

    assert feedback.error_code == "TCP_VELOCITY_LIMIT_EXCEEDED"
    assert calls == []


def test_reapproach_checks_subsequent_lift_before_first_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action = ActionPayload(
        action_id="recover",
        kind="skill",
        skill_name="GRASP",
        target_pose=(0.4, 0.06, 0.06),
        params={"reapproach": True},
    )
    limits = SafetyLimits(workspace=WorkspaceBounds(z_max=0.17))

    feedback, calls = _run_guarded_action(monkeypatch, action, limits)

    assert feedback.error_code == "WORKSPACE_BOUND_EXCEEDED"
    assert calls == []


def _run_guarded_action(
    monkeypatch: pytest.MonkeyPatch, action: ActionPayload, limits: SafetyLimits
) -> tuple[StepFeedback, list[str]]:
    adapter = BigSmallFrankaAdapter(safety_limits=limits.model_dump(mode="json"))
    monkeypatch.setitem(
        sys.modules, "cloud_edge_robot_arm.contracts", SimpleNamespace(Pose=SimpleNamespace)
    )
    backend = SimpleNamespace(total_physics_steps=0, get_sim_time=lambda: 0.0)
    state = SimpleNamespace(
        tcp_pose=SimpleNamespace(x=0.4, y=0.0, z=0.06),
        gripper_open=False,
        holding_object_id="object" if action.skill_name == "PLACE" else None,
        estop_engaged=False,
        collision_detected=False,
    )
    calls: list[str] = []

    def move(*_args: object, **_params: object) -> SimpleNamespace:
        calls.append("actuation")
        return SimpleNamespace(success=True, error_code=None)

    adapter._capture = SimpleNamespace(_backend=backend)
    adapter._robot = SimpleNamespace(
        get_state=lambda: state,
        _move=move,
        home=move,
        retreat=move,
        move_above=move,
        approach=move,
        grasp=move,
        lift=move,
        place=move,
        move_to_region=move,
        release=move,
    )
    monkeypatch.setattr(
        adapter,
        "observe",
        lambda: ObservationPayload(
            observation_id="frame",
            episode_id="episode",
            step_index=1,
            sim_time_s=0.0,
            wall_time_s=0.0,
            context_hash="context",
            tcp_pose=(0.4, 0, 0.06, 0, 0, 0),
        ),
    )
    return adapter.step(action), calls
