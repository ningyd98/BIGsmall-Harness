"""Zero-GT deterministic RGB-D + PD baseline for ManiSkill3 PickCube-v1.

Explicitly labeled as `scripted_rgbd_pd_baseline` (not a VLA policy): estimates the
red cube 3D position strictly from calibrated online camera RGB-D frames and drives
`pd_ee_delta_pose` actions guarded by workspace and finite-bound checks.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from bigsmall_harness.schemas import ActionPayload, CameraFramePayload, ObservationPayload


def estimate_red_cube_rgbd(
    camera: CameraFramePayload,
) -> tuple[tuple[float, float, float] | None, int]:
    """Deproject pure red-cube pixels from calibrated RGB-D frame into world 3D coordinates."""
    if not camera.rgb_png_base64 or not camera.depth_float32_base64:
        return None, 0
    if (
        camera.intrinsics is None
        or camera.camera_to_world is None
        or len(camera.camera_to_world) != 16
    ):
        return None, 0
    image = Image.open(io.BytesIO(base64.b64decode(camera.rgb_png_base64))).convert("RGB")
    rgb = np.asarray(image, dtype=np.int32)
    depth_bytes = base64.b64decode(camera.depth_float32_base64)
    depth_m = np.frombuffer(depth_bytes, dtype=np.float32).reshape((camera.height, camera.width))

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    mask = (red > 130) & (green < 45) & (blue < 45) & ((red - np.maximum(green, blue)) > 95)
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None, 0

    zs = depth_m[ys, xs].astype(np.float64)
    valid = np.isfinite(zs) & (zs > 0.05) & (zs < 2.0)
    if not np.any(valid):
        return None, 0

    u = xs[valid].astype(np.float64)
    v = ys[valid].astype(np.float64)
    z = zs[valid]
    fx, fy, cx, cy = camera.intrinsics
    pts_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z, np.ones_like(z)], axis=1)
    t_cw = np.asarray(camera.camera_to_world, dtype=np.float64).reshape((4, 4))
    pts_world = (t_cw @ pts_cam.T).T[:, :3]

    est_x = float(0.5 * (np.percentile(pts_world[:, 0], 10) + np.percentile(pts_world[:, 0], 90)))
    est_y = float(0.5 * (np.percentile(pts_world[:, 1], 10) + np.percentile(pts_world[:, 1], 90)))
    est_z = max(0.02, float(np.median(pts_world[:, 2])))
    return (est_x, est_y, est_z), int(valid.sum())


@dataclass
class ManiSkillRGBDPDPolicy:
    """Four-stage zero-GT scripted RGB-D PD controller with SafetyShield-compatible bounds."""

    policy_type: str = "scripted_rgbd_pd_baseline"
    stage: str = "hover"
    close_steps: int = 0
    step_count: int = 0
    cube_est: tuple[float, float, float] | None = None
    red_pixels: int = 0
    safety_blocks: int = 0

    def reset(self) -> None:
        self.stage = "hover"
        self.close_steps = 0
        self.step_count = 0
        self.cube_est = None
        self.red_pixels = 0
        self.safety_blocks = 0

    def propose(self, observation: ObservationPayload) -> ActionPayload:
        if self.cube_est is None and observation.cameras:
            est, n_px = estimate_red_cube_rgbd(observation.cameras[0])
            self.cube_est = est
            self.red_pixels = n_px
        if self.cube_est is None:
            self.safety_blocks += 1
            return ActionPayload(
                action_id=f"ms-pd-hold-{self.step_count}",
                kind="hold",
                hold_duration_s=0.05,
            )

        goal_raw = observation.metadata.get("task_goal_xyz_m")
        goal = (
            (float(goal_raw[0]), float(goal_raw[1]), float(goal_raw[2]))
            if isinstance(goal_raw, list) and len(goal_raw) >= 3
            else (self.cube_est[0], self.cube_est[1], 0.20)
        )
        tcp = (
            float(observation.tcp_pose[0]),
            float(observation.tcp_pose[1]),
            float(observation.tcp_pose[2]),
        )

        if self.stage == "hover":
            target = (self.cube_est[0], self.cube_est[1], 0.10)
            gripper_open = True
            if _dist3(target, tcp) < 0.02:
                self.stage = "descend"
        elif self.stage == "descend":
            target = (self.cube_est[0], self.cube_est[1], 0.022)
            gripper_open = True
            if _dist3(target, tcp) < 0.015:
                self.stage = "close"
                self.close_steps = 0
        elif self.stage == "close":
            target = (self.cube_est[0], self.cube_est[1], 0.022)
            gripper_open = False
            self.close_steps += 1
            if self.close_steps >= 6:
                self.stage = "lift_to_goal"
        elif self.stage == "lift_to_goal":
            target = goal
            gripper_open = False
            if _dist3(target, tcp) < 0.015:
                self.stage = "hold_goal"
        else:
            target = goal
            gripper_open = False

        gain = 4.0 if self.stage == "hold_goal" else 10.0
        limit = 0.15 if self.stage == "hold_goal" else 1.0
        dx = max(-limit, min(limit, (target[0] - tcp[0]) * gain))
        dy = max(-limit, min(limit, (target[1] - tcp[1]) * gain))
        dz = max(-limit, min(limit, (target[2] - tcp[2]) * gain))
        # SafetyShield finite + table floor clearance check
        if not all(math.isfinite(v) for v in (dx, dy, dz)) or (tcp[2] + dz * 0.1 < 0.010):
            dz = max(0.0, dz)
            self.safety_blocks += 1

        self.step_count += 1
        return ActionPayload(
            action_id=f"ms-pd-{self.stage}-{self.step_count}",
            kind="directional_delta",
            delta_pose=(dx, dy, dz),
            params={"gripper_open": gripper_open, "stage": self.stage},
        )


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
