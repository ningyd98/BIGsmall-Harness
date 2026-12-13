"""ARX X5 link6 <-> jaw centre in world metres (XPolicyLab e17e8b0, pose.py)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

TOP_DOWN_QUAT_WXYZ = (0.5, -0.5, 0.5, 0.5)
GRASP_POINT_OFFSET_M = 0.1501
JAW_DEPTH_M = 0.015
TABLE_SURFACE_Z = 0.765
TABLETOP_FLOOR_Z = TABLE_SURFACE_Z + JAW_DEPTH_M / 2
MIN_GRASP_Z = 0.70
LEFT_BASE = (-0.300, -0.450, 0.765)
RIGHT_BASE = (0.300, -0.450, 0.765)
AXES = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg")


def _unit(q: np.ndarray) -> np.ndarray:
    a = np.asarray(q, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all() or math.hypot(*a) < 1e-8:
        raise ValueError("invalid wxyz")
    return a / math.hypot(*a)


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(
        np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]
    )


def angles_to_quat(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """Extrinsic X, Y, Z rotations relative to the canonical down-facing flange."""
    q = np.asarray(TOP_DOWN_QUAT_WXYZ)
    for i, angle in enumerate((pitch_deg, roll_deg, yaw_deg)):
        half = math.radians(angle) / 2
        r = np.zeros(4)
        r[0], r[i + 1] = math.cos(half), math.sin(half)
        q = _product(r, q)
    return _unit(q)


def quat_to_angles(quat_wxyz: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = _product(_unit(quat_wxyz), np.array(TOP_DOWN_QUAT_WXYZ) * [1, -1, -1, -1])
    sine = 2 * (w * y - x * z)
    a, b = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    roll = math.atan2(sine, math.hypot(a, b))
    if math.hypot(a, b) < 1e-7:
        pitch, yaw = (
            math.atan2(math.copysign(1, sine) * 2 * (x * y - w * z), 1 - 2 * (x * x + z * z)),
            0.0,
        )
    else:
        pitch, yaw = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.atan2(b, a)
    return math.degrees(pitch), math.degrees(roll), math.degrees(yaw)


def tool_axis(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = _unit(quat_wxyz)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def grasp_xyz(pose: np.ndarray) -> np.ndarray:
    return np.asarray(pose[:3], dtype=float) + GRASP_POINT_OFFSET_M * tool_axis(pose[3:7])


def flange_to_grasp_values(flange_pose_7d: np.ndarray) -> dict[str, float]:
    pose = np.asarray(flange_pose_7d, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("expected finite 7D flange pose")
    return dict(zip(AXES, map(float, (*grasp_xyz(pose), *quat_to_angles(pose[3:]))), strict=True))


def grasp_values_to_flange(values: Mapping[str, float]) -> np.ndarray:
    target = np.array([values[k] for k in AXES], dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("nonfinite target")
    q = angles_to_quat(*target[3:])
    return np.asarray(np.r_[target[:3] - GRASP_POINT_OFFSET_M * tool_axis(q), q])


def interpolate_grasps(state: np.ndarray, targets: dict[int, np.ndarray]) -> np.ndarray:
    """Synchronized SLERP, with linear travel measured at the jaws, not at link6."""
    paths = {}
    steps = 6
    for off, goal in targets.items():
        start = state[off : off + 8]
        p, end = grasp_xyz(start), grasp_xyz(goal)
        q, r = _unit(start[3:7]), _unit(goal[3:7])
        if q @ r < 0:
            r = -r
        angle = math.acos(min(1.0, float(q @ r)))
        # Bound the flange travel by the translation plus the outer arc length.
        length = math.dist(p, end) + 2 * angle * GRASP_POINT_OFFSET_M
        steps = max(steps, math.ceil(length / 0.012), math.ceil(2 * angle / 0.09))
        paths[off] = (p, end, q, r, angle, goal[7])
    chunk = np.tile(state.astype(float), (steps, 1))
    for off, (p, end, q, r, angle, grip) in paths.items():
        for k, row in enumerate(chunk, 1):
            t = k / steps
            rot = (
                r
                if angle < 1e-8
                else _unit(q * math.sin((1 - t) * angle) + r * math.sin(t * angle))
            )
            row[off : off + 3] = p + (end - p) * t - GRASP_POINT_OFFSET_M * tool_axis(rot)
            row[off + 3 : off + 7] = rot
            row[off + 7] = grip
    return chunk
