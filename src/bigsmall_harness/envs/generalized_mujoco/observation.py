"""在线观测组装：只暴露相机、本体臂状态与在线感知结果。"""

from __future__ import annotations

import base64
import hashlib
import io
from datetime import timedelta
from typing import Any

import numpy as np
from PIL import Image

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.perception.moka_marker import estimate_moka_markers
from bigsmall_harness.perception.multi_object_rgbd import MultiObjectPerception
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload


def _png_base64(mask: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_observation(
    runtime: SceneRuntime,
    perception: MultiObjectPerception,
    *,
    episode_id: str,
    step_index: int,
    sim_time_s: float,
    wall_time_s: float,
    context_hash: str,
    instruction: str,
    camera_ids: list[str] | None = None,
) -> ObservationPayload:
    camera_ids = list(camera_ids) if camera_ids is not None else list(runtime.built.cam_names)
    cameras: list[CameraFramePayload] = [
        runtime.camera_payload(camera_id) for camera_id in camera_ids
    ]
    mask = runtime.arm_mask()
    primary_arm = "left" if "left" in runtime.arms else "single"
    arm_states = {arm: runtime.arm_state(arm) for arm in runtime.arms}
    foreground = runtime.arms[primary_arm]
    tcp = foreground.tcp_position()
    holding = runtime.holding_any
    active_effects = {
        "holding_object": holding,
        "grasp_aligned": False,
        "object_at_goal": False,
        "object_placed": False,
        "target_dropped": False,
        "abstained": False,
    }
    metadata: dict[str, Any] = {
        "instruction": instruction,
        "arm_mask_png_base64": _png_base64(mask),
        "arms": arm_states,
        "scene_id": runtime.built.spec.scene_id,
        "scene_family": runtime.built.spec.family,
        "scene_variant": runtime.built.special.get("variant", runtime.built.spec.scene_id),
        "available_cameras": camera_ids,
        "gripper_width_m": arm_states[primary_arm]["gripper_width_m"],
        "platform_visible": runtime.built.platform_joint is not None,
        "drawer_visible": runtime.built.drawer_joint is not None,
    }
    observation = ObservationPayload(
        observation_id=f"{episode_id}-obs-{step_index:04d}",
        episode_id=episode_id,
        step_index=step_index,
        sim_time_s=round(max(0.0, sim_time_s), 6),
        wall_time_s=round(max(0.0, wall_time_s), 6),
        clock_domain="SIM_TIME_V1",
        captured_at=SIM_EPOCH_UTC + timedelta(seconds=max(0.0, sim_time_s)),
        context_hash=context_hash,
        calibration_version=f"mujoco-v13-{runtime.built.spec.scene_id.lower()}",
        available_sensors=(*camera_ids, "proprio", "gripper_encoder", "wrist_ft"),
        sensor_status="VALID",
        identity_status="CONFIRMED",
        tcp_pose=(tcp[0], tcp[1], tcp[2], 0.0, 0.0, 0.0),
        wrist_wrench_nm=runtime.wrist_wrench(primary_arm),
        secondary_wrist_wrench_nm=runtime.wrist_wrench("right") if runtime.dual else None,
        gripper_open=arm_states[primary_arm]["gripper_width_m"] >= 0.045,
        cameras=tuple(cameras),
        active_effects=active_effects,
        metadata=metadata,
    )
    frame = perception.process(observation)
    if frame is not None:
        metadata.update(frame.to_metadata())
        if frame.table_z_m:
            metadata["online_table_z_m"] = round(frame.table_z_m, 5)
        if frame.entities:
            target = frame.entities[0]
            metadata["online_target_center_m"] = [round(v, 6) for v in target.position_m]
    moka = estimate_moka_markers(observation)
    metadata.update(moka.to_metadata())
    metadata["moka_overlay"] = [
        {
            "marker_id": detection.marker_id,
            "camera_id": detection.camera_id,
            "u": round(detection.u, 2),
            "v": round(detection.v, 2),
            "radius_px": round(detection.radius_px, 2),
        }
        for detection in moka.detections
    ]
    if runtime.built.spec.zones:
        zone = runtime.built.spec.zones[0]
        metadata["online_goal_center_m"] = [round(v, 6) for v in zone.center_m]
        metadata["online_zone_id"] = zone.zone_id
    # 在线可观测的 MTL 状态（来自仿真传感器/关节读数，而非真值物体 ID）。
    if runtime.built.drawer_joint:
        opening = runtime.drawer_position()
        metadata["online_drawer_opening_m"] = round(opening, 6)
    if runtime.built.platform_joint:
        metadata["online_platform_position_m"] = round(runtime.platform_position(), 6)
    return observation.model_copy(update={"metadata": metadata})


def stable_context_hash(scene_id: str, seed: int, episode_id: str) -> str:
    payload = f"{scene_id}:{seed}:{episode_id}:mujoco-v13"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
