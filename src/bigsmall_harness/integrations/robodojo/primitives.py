"""Generic table-relative manipulation. All submitted poses refer to the observed X5 link6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera_geometry import pixel_to_table_xyz
from .omlx_planner import Adjust, Arm, Hold, Home, Pick, Place, Plan, Slide

TABLE_Z = 0.76
# Public X5 robot_config.yml gripper_bias, measured along the hand's +X axis.
TIP_FROM_LINK6_M = 0.145
HOVER_M = 0.10


def unit_quat(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm < 1e-6 or not np.isfinite(norm):
        raise ValueError("Invalid EE quaternion")
    return np.asarray(q / norm, dtype=float)


def yaw_quat(q: np.ndarray, degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees) / 2
    c, s = np.cos(angle), np.sin(angle)
    w, x, y, z = q
    return unit_quat(np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]))


def _ground(u: float, v: float, height: float) -> np.ndarray:
    xyz = np.array(pixel_to_table_xyz(u * 639 / 1000, v * 479 / 1000, TABLE_Z + height))
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Undefined ray-plane intersection")
    # For a downward gripper the controlled link lies above the fingertip.
    xyz[2] += TIP_FROM_LINK6_M
    return xyz


@dataclass
class Trajectory:
    arm: Arm
    waypoints: list[np.ndarray]
    target_xy: tuple[float, float] | None


def trajectory(plan: Plan, state: np.ndarray, home: np.ndarray) -> Trajectory:
    arm: Arm = getattr(plan, "arm", None) or "left"
    if isinstance(plan, Hold):
        return Trajectory(arm, [state[:8].copy()], None)
    point: np.ndarray | None = None
    if isinstance(plan, (Pick, Place)):
        height = plan.z_offset_m if isinstance(plan, Pick) else plan.z_release_m
        point = _ground(plan.u_norm, plan.v_norm, height)
    elif isinstance(plan, Slide):
        point = _ground(plan.start_u, plan.start_v, plan.z_m)
    if point is not None and plan.arm is None:
        arm = "left" if point[0] < 0 else "right"
    off = 0 if arm == "left" else 8
    pose = state[off : off + 8]
    if isinstance(plan, Home):
        return Trajectory(arm, [home[off : off + 8].copy()], None)
    if isinstance(plan, Adjust):
        target = np.r_[
            pose[:3] + [plan.dx, plan.dy, plan.dz], yaw_quat(pose[3:7], plan.dyaw_deg), plan.gripper
        ]
        return Trajectory(arm, [target], None)
    assert point is not None
    yaw = 0.0 if isinstance(plan, Slide) else plan.yaw_deg
    downward = yaw_quat(np.array([2**-0.5, 0, 2**-0.5, 0]), yaw)
    above = point + [0, 0, HOVER_M]
    carry = float(pose[7]) if isinstance(plan, Place) else float(isinstance(plan, Pick))
    waypoints = [np.r_[above, downward, carry], np.r_[point, downward, carry]]
    if isinstance(plan, Slide):
        end = _ground(plan.end_u, plan.end_v, plan.z_m)
        waypoints.extend(
            [np.r_[end, downward, carry], np.r_[end + [0, 0, HOVER_M], downward, carry]]
        )
    else:
        release = float(isinstance(plan, Place))
        waypoints.extend([np.r_[point, downward, release], np.r_[above, downward, release]])
    return Trajectory(arm, waypoints, (float(point[0]), float(point[1])))


def interpolate(state: np.ndarray, arm: Arm, waypoint: np.ndarray) -> np.ndarray:
    """Re-anchor each segment at measured state; choose quaternion shortest arc."""
    off = 0 if arm == "left" else 8
    old = state[off : off + 8]
    q0, q1 = unit_quat(old[3:7]), unit_quat(waypoint[3:7])
    if float(q0 @ q1) < 0:
        q1 = -q1
    travel = float(np.linalg.norm(waypoint[:3] - old[:3]))
    rot = 2 * np.arccos(np.clip(q0 @ q1, -1, 1))
    steps = int(
        np.clip(np.ceil(max(travel / 0.012, rot / 0.10, abs(waypoint[7] - old[7]) * 10)), 8, 40)
    )
    alpha = (np.arange(steps, dtype=float)[:, None] + 1) / steps
    chunk = np.tile(state, (steps, 1))
    chunk[:, off : off + 8] = old + (waypoint - old) * alpha
    blended = q0 + (q1 - q0) * alpha
    chunk[:, off + 3 : off + 7] = blended / np.linalg.norm(blended, axis=1, keepdims=True)
    return chunk
