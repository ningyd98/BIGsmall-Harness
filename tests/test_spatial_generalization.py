from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.app.planner import NaturalLanguageDAGPlanner
from bigsmall_harness.envs.mujoco_rgbd import measure_table_surface, unproject_image_uv
from bigsmall_harness.models.gateway import ModelResponse
from bigsmall_harness.perception.pipeline import PerceptionPipeline
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload
from bigsmall_harness.skills import SkillContext

_APP = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"
_PROFILES = _APP.parent / "profiles"


def _synthetic_rgbd_frame() -> CameraFramePayload:
    width, height = 64, 48
    fx = fy = 60.0
    cx, cy = 31.5, 23.5
    # Camera at (0.50, 0.0, 1.40) looking straight down (-Z), +u -> +X, +v -> -Y.
    camera_to_world = (
        1.0,
        0.0,
        0.0,
        0.50,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        1.40,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.zeros((height, width), dtype="<f4")
    # Bright tabletop covering central region rows 6..42, cols 8..56 at z_world = 0.0 (depth = 1.4).
    rgb[6:42, 8:56] = 210
    depth[6:42, 8:56] = 1.40
    # Simulate an occluded arm patch at the center pixel with depth=0.
    depth[22:26, 30:34] = 0.0

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return CameraFramePayload(
        camera_id="overhead_rgbd",
        width=width,
        height=height,
        rgb_png_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
        depth_float32_base64=base64.b64encode(depth.tobytes()).decode("ascii"),
        intrinsics=(fx, fy, cx, cy),
        camera_to_world=camera_to_world,
        calibration_version="mujoco-cal-v1",
    )


def test_measure_table_surface_and_unproject_image_uv_zero_gt() -> None:
    frame = _synthetic_rgbd_frame()
    surface = measure_table_surface(frame)
    assert surface.center is not None
    assert surface.bounds_xy is not None
    assert surface.pixels > 500
    assert surface.center[0] == pytest.approx(0.50, abs=0.03)
    assert surface.center[1] == pytest.approx(0.0, abs=0.03)
    assert surface.surface_z_m == pytest.approx(0.0, abs=0.005)

    # Center pixel has missing depth=0 -> ray-plane intersection recovers (0.50, 0.0, 0.0).
    center_pt = unproject_image_uv(frame, 0.5, 0.5, fallback_z_m=0.0)
    assert center_pt is not None
    assert center_pt[0] == pytest.approx(0.50, abs=0.02)
    assert center_pt[1] == pytest.approx(0.0, abs=0.02)
    assert center_pt[2] == pytest.approx(0.0, abs=0.005)

    # Right & upper pixel (u > 0.5 -> +X, v < 0.5 -> +Y).
    upper_right = unproject_image_uv(frame, 0.75, 0.25, fallback_z_m=0.0)
    assert upper_right is not None
    assert upper_right[0] > 0.65
    assert upper_right[1] > 0.15


def test_rgbd_perception_sets_object_placed_without_false_target_dropped() -> None:
    frame = _synthetic_rgbd_frame()
    pipeline = PerceptionPipeline()

    obs_holding = ObservationPayload(
        observation_id="obs-1",
        episode_id="ep-spatial",
        step_index=1,
        sim_time_s=1.0,
        wall_time_s=1.0,
        clock_domain="SIM_TIME_V1",
        context_hash="ctx-1",
        calibration_version="mujoco-cal-v1",
        available_sensors=("overhead_rgbd", "proprio"),
        sensor_status="VALID",
        identity_status="CONFIRMED",
        tcp_pose=(0.48, 0.0, 0.18, 0.0, 0.0, 0.0),
        gripper_open=False,
        estop_engaged=False,
        cameras=(frame,),
        active_effects={
            "holding_object": True,
            "grasp_aligned": False,
            "object_at_goal": False,
            "object_placed": False,
            "target_dropped": False,
        },
        metadata={
            "online_target_center_m": [0.48, 0.0, 0.12],
            "online_goal_center_m": [0.20, 0.25, 0.004],
            "online_table_center_m": [0.489, 0.0, 0.0],
            "online_table_bounds_xy_m": [0.0, 0.98, -0.44, 0.44],
            "online_geometric_error_bound_m": 0.0025,
        },
    )
    w1 = pipeline.process(obs_holding)
    assert "table_center" in w1.entities
    assert w1.predicates["table_localized"] is True
    assert "table_center" in w1.proprio["table_anchors_m"]
    assert "table_lower_right" in w1.proprio["table_anchors_m"]

    obs_placed_center = obs_holding.model_copy(
        update={
            "observation_id": "obs-2",
            "step_index": 2,
            "sim_time_s": 2.0,
            "context_hash": "ctx-2",
            "gripper_open": True,
            "active_effects": {
                "holding_object": False,
                "grasp_aligned": False,
                "object_at_goal": False,
                "object_placed": True,
                "target_dropped": False,
            },
            "metadata": {
                **obs_holding.metadata,
                "online_target_center_m": [0.489, 0.0, 0.035],
            },
        }
    )
    w2 = pipeline.process(obs_placed_center)
    assert w2.predicates["object_placed"] is True
    assert w2.predicates["object_at_goal"] is False
    assert w2.predicates["target_dropped"] is False


def test_planner_exposes_spatial_anchors_and_accepts_non_goal_placement(tmp_path: Path) -> None:
    spec = AppSpec.from_yaml(_APP, profile=_PROFILES / "mujoco_franka.yaml")
    app = EmbodiedApp(spec.model_copy(update={"session_root": tmp_path / "sessions"}))
    skills = [app.skills.get(name).spec for name in spec.skills]
    planner = NaturalLanguageDAGPlanner(skills)

    frame = _synthetic_rgbd_frame()
    obs = ObservationPayload(
        observation_id="obs-plan",
        episode_id="ep-plan",
        step_index=0,
        sim_time_s=0.5,
        wall_time_s=0.5,
        clock_domain="SIM_TIME_V1",
        context_hash="ctx-plan",
        calibration_version="mujoco-cal-v1",
        available_sensors=("overhead_rgbd", "proprio"),
        sensor_status="VALID",
        identity_status="CONFIRMED",
        tcp_pose=(0.35, 0.0, 0.35, 0.0, 0.0, 0.0),
        gripper_open=True,
        estop_engaged=False,
        cameras=(frame,),
        active_effects={"holding_object": False},
        metadata={
            "online_target_center_m": [0.40, -0.04, 0.04],
            "online_goal_center_m": [0.20, 0.25, 0.004],
            "online_table_center_m": [0.489, 0.0, 0.0],
            "online_table_bounds_xy_m": [0.0, 0.98, -0.44, 0.44],
            "online_geometric_error_bound_m": 0.0025,
        },
    )
    world = PerceptionPipeline().process(obs)
    seen_prompt: list[str] = []

    def fake_request(messages: list[dict[str, object]], image: object) -> ModelResponse:
        del image
        seen_prompt.append(str(messages[1]["content"]))
        payload = {
            "reasoning_summary": "扫描并定位方块后抓取并放到桌子正中心。",
            "steps": [
                {"step_id": "s1", "skill_name": "scan_workspace", "inputs": {}, "depends_on": []},
                {
                    "step_id": "s2",
                    "skill_name": "locate_object",
                    "inputs": {},
                    "depends_on": ["s1"],
                },
                {
                    "step_id": "s3",
                    "skill_name": "approach_grasp",
                    "inputs": {},
                    "depends_on": ["s2"],
                },
                {"step_id": "s4", "skill_name": "grasp", "inputs": {}, "depends_on": ["s3"]},
                {
                    "step_id": "s5",
                    "skill_name": "transport_and_place",
                    "inputs": {"anchor": "table_center"},
                    "depends_on": ["s4"],
                },
            ],
        }
        return ModelResponse(
            text=json.dumps(payload, ensure_ascii=False),
            tier="edge",
            latency_ms=10.0,
            tokens=120,
            model="fake-model",
        )

    plan = planner.plan("把黄色方框放到桌子的正中心", world, fake_request)
    assert "spatial_frame" in seen_prompt[0]
    assert "table_center" in seen_prompt[0]
    assert plan.steps[-1].skill_name == "transport_and_place"
    assert plan.steps[-1].inputs == {"anchor": "table_center"}

    # Verify SkillContext resolves image_uv and offset_xy_m accurately too.
    ctx = SkillContext(world, obs, driver_name="mujoco_franka")
    place_skill = app.skills.get("transport_and_place")
    (act_uv,) = place_skill.implementation(ctx, {"image_uv": [0.5, 0.5]})
    assert act_uv.target_pose is not None
    assert math.hypot(act_uv.target_pose[0] - 0.50, act_uv.target_pose[1] - 0.0) <= 0.03
