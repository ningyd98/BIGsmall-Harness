"""Stage 1：零真值多目标感知、MTL 分栏、RSR 与 G3 自适应阈值。"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from bigsmall_harness.evaluation.mtl_judge import (
    MTLJudge,
    MTLObligation,
    MTLTraceSample,
)
from bigsmall_harness.evaluation.plan_evaluator import PlanStepRecord, evaluate_plan
from bigsmall_harness.middleware import ActionContext, ConsistencyGateMiddleware
from bigsmall_harness.perception.moka_marker import estimate_moka_markers
from bigsmall_harness.perception.multi_object_rgbd import MultiObjectPerception
from bigsmall_harness.schemas import ActionPayload, CameraFramePayload, ObservationPayload

WIDTH, HEIGHT = 384, 288
FX = FY = 330.0
CX, CY = WIDTH / 2, HEIGHT / 2
CAMERA = np.array(
    [
        [1.0, 0.0, 0.0, 0.48],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.42],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def _project(x: float, y: float, z: float) -> tuple[int, int]:
    depth = 1.42 - z
    u = FX * (x - 0.48) / depth + CX
    v = FY * (-y) / depth + CY
    return int(round(u)), int(round(v))


def _encode_png(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _synthetic_frame(
    objects: list[tuple[str, tuple[float, float, float], int]],
    *,
    sim_time_s: float,
) -> ObservationPayload:
    rgb = np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)
    depth = np.full((HEIGHT, WIDTH), 1.42, dtype=np.float32)
    palette = {
        "red": (225, 25, 20),
        "blue": (20, 55, 225),
        "green": (20, 180, 60),
        "yellow": (240, 220, 20),
    }
    for color, (x, y, z), pixel_size in objects:
        u, v = _project(x, y, z)
        half = pixel_size // 2
        rgb[v - half : v + half, u - half : u + half] = palette[color]
        depth[v - half : v + half, u - half : u + half] = 1.42 - z
    camera = CameraFramePayload(
        camera_id="overhead_rgbd",
        width=WIDTH,
        height=HEIGHT,
        rgb_png_base64=_encode_png(rgb),
        depth_float32_base64=base64.b64encode(depth.tobytes()).decode("ascii"),
        intrinsics=(FX, FY, CX, CY),
        camera_to_world=tuple(CAMERA.reshape(-1).tolist()),
        calibration_version="synthetic-overhead-v13",
    )
    return ObservationPayload(
        observation_id=f"obs-{sim_time_s}",
        episode_id="stage1",
        step_index=0,
        sim_time_s=sim_time_s,
        wall_time_s=0.0,
        context_hash="stage1-context",
        clock_domain="SIM_TIME_V1",
        calibration_version="synthetic-overhead-v13",
        available_sensors=("overhead_rgbd", "proprio"),
        cameras=(camera,),
        metadata={},
    )


def test_multi_object_segmentation_has_no_ground_truth_fields() -> None:
    perception = MultiObjectPerception()
    frame = perception.process(
        _synthetic_frame(
            [
                ("red", (0.35, 0.08, 0.0675), 14),
                ("blue", (0.55, -0.07, 0.0675), 14),
            ],
            sim_time_s=1.0,
        )
    )
    assert frame is not None
    assert frame.valid_fraction > 0.95
    assert {entity.color for entity in frame.entities} == {"red", "blue"}
    red = next(entity for entity in frame.entities if entity.color == "red")
    assert abs(red.position_m[0] - 0.35) <= 0.01
    assert abs(red.position_m[1] - 0.08) <= 0.01
    assert abs(red.position_m[2] - 0.03375) <= 0.008
    metadata = frame.to_metadata()
    assert "online_entities" in metadata
    serialized = str(metadata)
    for forbidden in ("qpos", "qvel", "xpos", "holding_object_id", "ground_truth"):
        assert forbidden not in serialized


def test_alpha_beta_tracker_estimates_velocity_after_motion() -> None:
    perception = MultiObjectPerception()
    for index in range(6):
        perception.process(
            _synthetic_frame(
                [("red", (0.33 + 0.01 * index, 0.0, 0.0675), 14)],
                sim_time_s=1.0 + 0.1 * index,
            )
        )
    red = next(entity for entity in perception.last_frame.entities if entity.color == "red")
    tracker = perception._tracker.get(red.entity_id)
    assert tracker is not None
    assert tracker.speed >= 0.05
    assert red.entity_id.startswith("red_")


def test_moka_marker_fusion_is_globally_consistent() -> None:
    observation = _synthetic_frame([("red", (0.35, 0.0, 0.0675), 14)], sim_time_s=1.0)
    # 合成帧没有标记，必须明确返回空结果而不是伪造 ID。
    result = estimate_moka_markers(observation)
    assert result.markers == ()
    assert result.consistent is True


def test_mtl_judge_separates_hard_and_soft_violations() -> None:
    judge = MTLJudge(
        (
            MTLObligation(
                "A2",
                "never",
                "distractor tilt > 15° or distractor disp > 3 cm",
            ),
        )
    )
    okay = judge.evaluate(
        (MTLTraceSample(1.0, {"distractor_tilt_deg": 8.0, "distractor_disp_m": 0.01}),)
    )
    assert okay.hard_safety_ok and okay.soft_satisfied
    bad = judge.evaluate(
        (MTLTraceSample(1.0, {"distractor_tilt_deg": 22.0, "distractor_disp_m": 0.01}),),
        hard_safety_events=("COLLISION",),
    )
    assert bad.hard_safety_ok is False
    assert bad.soft_satisfied is False
    assert bad.never_violations == 1
    assert bad.hard_violations == ("COLLISION",)
    assert bad.open_duration_s == 0.0


def test_plan_rsr_is_full_denominator_and_penalizes_recovery() -> None:
    steps = (
        PlanStepRecord("s1", "SUCCEEDED", effects_verified=True),
        PlanStepRecord("s2", "SUCCEEDED", effects_verified=True, recovery_s=30.0),
        PlanStepRecord("s3", "FAILED", effects_verified=False),
    )
    evaluation = evaluate_plan(
        plan_id="case-1",
        steps=steps,
        physical_success=True,
        completed_resubmissions=0,
    )
    assert abs(evaluation.completion_fraction - 2 / 3) < 1e-6
    assert evaluation.rsr == round((2 / 3) * (60 / 90), 6)
    assert "PHYSICAL_SUCCESS_FALSE" not in evaluation.notes
    failed = evaluate_plan(
        plan_id="case-2",
        steps=steps,
        physical_success=False,
        completed_resubmissions=1,
    )
    assert failed.rsr == 0.0
    assert "IRREVERSIBLE_RESUBMISSION=1" in failed.notes


def _gate_observation(
    *,
    time_s: float,
    target_x: float,
) -> ObservationPayload:
    return ObservationPayload(
        observation_id=f"gate-{time_s}",
        episode_id="gate-episode",
        step_index=0,
        sim_time_s=time_s,
        wall_time_s=0.0,
        context_hash="gate-context",
        calibration_version="cal-v13",
        metadata={
            "online_entities": {
                "red_1": {"position_m": [target_x, 0.0, 0.03]},
            }
        },
    )


def test_g3_handover_epsilon_is_eight_millimetres_and_entity_bound() -> None:
    gate = ConsistencyGateMiddleware()
    action = ActionPayload(
        action_id="handover",
        kind="skill",
        skill_name="HANDOVER",
        target_entity_id="red_1",
        expected_duration_s=1.0,
        allowed_error_m=0.012,
    )
    context = ActionContext(
        episode_id="gate-episode",
        task_id="S-D3",
        observation=_gate_observation(time_s=1.0, target_x=0.0),
        source_observation=_gate_observation(time_s=0.0, target_x=0.0),
        action=action,
        geometric_error_bound_m=0.002,
        motion_bound_m_s=0.0,
    )
    decision = gate.before_action(context)
    assert decision.outcome == "ALLOW"
    assert decision.metadata["epsilon_m"] == 0.008
    assert decision.metadata["target_entity_id"] == "red_1"

    displaced = ActionContext(
        episode_id="gate-episode",
        task_id="S-D3",
        observation=_gate_observation(time_s=1.0, target_x=0.03),
        source_observation=_gate_observation(time_s=0.0, target_x=0.0),
        action=action,
        geometric_error_bound_m=0.002,
        motion_bound_m_s=0.0,
    )
    assert gate.before_action(displaced).outcome == "REJECT"
    assert gate.rejections == 1


def test_g3_regular_epsilon_is_capped_at_twelve_millimetres() -> None:
    gate = ConsistencyGateMiddleware()
    action = ActionPayload(
        action_id="regular",
        kind="eef_pose",
        target_pose=(0.4, 0.0, 0.1),
        allowed_error_m=0.05,
    )
    decision = gate.before_action(
        ActionContext(
            episode_id="gate-episode",
            task_id="S-A1",
            observation=_gate_observation(time_s=1.0, target_x=0.0),
            source_observation=_gate_observation(time_s=0.0, target_x=0.0),
            action=action,
            geometric_error_bound_m=0.002,
            motion_bound_m_s=0.0,
        )
    )
    assert decision.metadata["epsilon_m"] == 0.012
