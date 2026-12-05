"""MOKA 多视角标记：三视角全局一致编号 [1..K] 与射线三角化。"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload

# 多视角标记颜色表；ID 从 1 开始，跨相机全局一致。
MARKER_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 128, 255),
)
MARKER_HSV_RANGES: tuple[tuple[tuple[int, int], ...], ...] = (
    ((88, 102),),
    ((138, 158),),
    ((20, 35),),
    ((8, 20),),
)
_MIN_MARKER_PX = 10


@dataclass(frozen=True)
class MarkerDetection:
    marker_id: int
    camera_id: str
    u: float
    v: float
    radius_px: float
    confidence: float


@dataclass(frozen=True)
class MarkerPose:
    marker_id: int
    position_m: tuple[float, float, float]
    reprojection_error_px: float
    views: tuple[str, ...]
    confidence: float


@dataclass(frozen=True)
class MokaResult:
    markers: tuple[MarkerPose, ...]
    detections: tuple[MarkerDetection, ...]
    global_ids: tuple[int, ...]
    consistent: bool

    def to_metadata(self) -> dict[str, Any]:
        return {
            "moka_markers": {
                str(marker.marker_id): {
                    "position_m": [round(value, 6) for value in marker.position_m],
                    "reprojection_error_px": round(marker.reprojection_error_px, 4),
                    "views": list(marker.views),
                    "confidence": round(marker.confidence, 4),
                }
                for marker in self.markers
            },
            "moka_global_ids": list(self.global_ids),
            "moka_consistent": self.consistent,
        }


def _decode(frame: CameraFramePayload) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if frame.rgb_png_base64 is None or frame.intrinsics is None or frame.camera_to_world is None:
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(frame.rgb_png_base64, validate=True))) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        intrinsics = np.asarray(frame.intrinsics, dtype=np.float64)
        transform = np.asarray(frame.camera_to_world, dtype=np.float64).reshape(4, 4)
    except (ValueError, OSError):
        return None
    if intrinsics.shape != (4,) or transform.shape != (4, 4):
        return None
    return rgb, intrinsics, transform


def detect_markers_in_camera(frame: CameraFramePayload) -> tuple[MarkerDetection, ...]:
    decoded = _decode(frame)
    if decoded is None:
        return ()
    rgb, intrinsics, _ = decoded
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    detections: list[MarkerDetection] = []
    for index, ranges in enumerate(MARKER_HSV_RANGES):
        mask = (sat >= 90) & (val >= 80)
        selected = np.zeros(hue.shape, dtype=bool)
        for low, high in ranges:
            selected |= (hue >= low) & (hue <= high)
        mask &= selected
        if not np.any(mask):
            continue
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        for label_id in range(1, count):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area < _MIN_MARKER_PX:
                continue
            width = int(stats[label_id, cv2.CC_STAT_WIDTH])
            height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            if width <= 0 or height <= 0:
                continue
            aspect = width / height
            if not 0.65 <= aspect <= 1.55:
                continue
            u, v = (float(value) for value in centroids[label_id])
            detections.append(
                MarkerDetection(
                    marker_id=index + 1,
                    camera_id=frame.camera_id,
                    u=u,
                    v=v,
                    radius_px=0.5 * (width + height) * 0.5,
                    confidence=min(1.0, area / 80.0),
                )
            )
    return tuple(detections)


def _ray(
    intrinsics: np.ndarray, transform: np.ndarray, u: float, v: float
) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = intrinsics
    direction_camera = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    direction_world = transform[:3, :3] @ direction_camera
    direction_world /= np.linalg.norm(direction_world)
    return transform[:3, 3].copy(), direction_world


def _triangulate(observations: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """最小二乘最近点；返回世界坐标与平均射线残差（米）。"""
    if len(observations) < 2:
        raise ValueError("triangulation requires at least two rays")
    a = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    identity = np.eye(3)
    for origin, direction in observations:
        projection = identity - np.outer(direction, direction)
        a += projection
        b += projection @ origin
    point = np.linalg.solve(a, b)
    residuals = []
    for origin, direction in observations:
        delta = point - origin
        residuals.append(float(np.linalg.norm(delta - direction * float(delta @ direction))))
    return point, float(np.mean(residuals))


def _project(
    intrinsics: np.ndarray, transform: np.ndarray, point: np.ndarray
) -> tuple[float, float]:
    fx, fy, cx, cy = intrinsics
    camera = transform[:3, :3].T @ (point - transform[:3, 3])
    depth = max(1e-6, float(camera[2]))
    return float(fx * camera[0] / depth + cx), float(fy * camera[1] / depth + cy)


def estimate_moka_markers(
    observation: ObservationPayload,
    *,
    max_reprojection_error_px: float = 6.0,
) -> MokaResult:
    camera_map = {camera.camera_id: camera for camera in observation.cameras}
    detections: list[MarkerDetection] = []
    decoded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for camera_id, camera in camera_map.items():
        found = detect_markers_in_camera(camera)
        detections.extend(found)
        value = _decode(camera)
        if value is not None:
            _, intrinsics, transform = value
            decoded[camera_id] = (intrinsics, transform)
    by_id: dict[int, list[MarkerDetection]] = {}
    for detection in detections:
        by_id.setdefault(detection.marker_id, []).append(detection)
    markers: list[MarkerPose] = []
    for marker_id in sorted(by_id):
        views = sorted(by_id[marker_id], key=lambda item: item.confidence, reverse=True)
        usable = [view for view in views if view.camera_id in decoded]
        if len(usable) < 2:
            continue
        rays = [
            _ray(
                decoded[view.camera_id][0],
                decoded[view.camera_id][1],
                view.u,
                view.v,
            )
            for view in usable
        ]
        point, ray_residual = _triangulate(rays)
        reprojection_errors = []
        for view in usable:
            intrinsics, transform = decoded[view.camera_id]
            projected = _project(intrinsics, transform, point)
            reprojection_errors.append(math.hypot(projected[0] - view.u, projected[1] - view.v))
        mean_error = float(np.mean(reprojection_errors))
        if mean_error > max_reprojection_error_px:
            continue
        markers.append(
            MarkerPose(
                marker_id=marker_id,
                position_m=(float(point[0]), float(point[1]), float(point[2])),
                reprojection_error_px=mean_error,
                views=tuple(view.camera_id for view in usable),
                confidence=min(1.0, float(np.mean([view.confidence for view in usable]))),
            )
        )
    ids = tuple(marker.marker_id for marker in markers)
    return MokaResult(
        markers=tuple(markers),
        detections=tuple(detections),
        global_ids=ids,
        consistent=ids == tuple(sorted(ids)) and len(ids) == len(set(ids)),
    )


def marker_pair_distance_m(result: MokaResult, first: int, second: int) -> float | None:
    by_id = {marker.marker_id: marker for marker in result.markers}
    if first not in by_id or second not in by_id:
        return None
    a = np.asarray(by_id[first].position_m)
    b = np.asarray(by_id[second].position_m)
    return float(np.linalg.norm(a - b))


def draw_marker_overlay(rgb: np.ndarray, detections: tuple[MarkerDetection, ...]) -> np.ndarray:
    canvas = rgb.copy()
    for detection in detections:
        color = MARKER_COLORS[(detection.marker_id - 1) % len(MARKER_COLORS)]
        center = (int(round(detection.u)), int(round(detection.v)))
        cv2.circle(canvas, center, int(max(3, detection.radius_px)), color, 1)
        cv2.putText(
            canvas,
            str(detection.marker_id),
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
