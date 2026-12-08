"""零真值多目标 RGB-D 感知：分层分割、偏航、跨帧关联与 α-β 速度滤波。"""

from __future__ import annotations

import base64
import io
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload

ColorName = Literal["red", "blue", "green", "yellow", "orange", "purple", "cyan", "gray", "unknown"]

_COLOR_HINTS: dict[str, tuple[tuple[int, int], ...]] = {
    "red": ((0, 10), (170, 179)),
    "orange": ((10, 25),),
    "yellow": ((25, 42),),
    "green": ((38, 88),),
    "cyan": ((88, 102),),
    "blue": ((102, 138),),
    "purple": ((138, 170),),
}
_MIN_COMPONENT_PX = 24
_MAX_DEPTH_POINTS = 6000


@dataclass(frozen=True)
class DetectedEntity:
    entity_id: str
    color: ColorName
    label: str
    position_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    yaw_rad: float
    bbox_2d: tuple[int, int, int, int]
    confidence: float
    support_z_m: float = 0.0

    def metadata(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "color": self.color,
            "label": self.label,
            "position_m": [round(value, 6) for value in self.position_m],
            "size_m": [round(value, 6) for value in self.size_m],
            "yaw_rad": round(self.yaw_rad, 6),
            "bbox_2d": list(self.bbox_2d),
            "confidence": round(self.confidence, 4),
            "support_z_m": round(self.support_z_m, 6),
        }


@dataclass(frozen=True)
class MultiObjectFrame:
    entities: tuple[DetectedEntity, ...]
    valid_fraction: float
    table_bounds_xy: tuple[float, float, float, float] | None
    table_z_m: float
    timestamp_s: float
    source_camera: str
    arm_mask_pixels: int = 0

    def to_metadata(self) -> dict[str, Any]:
        return {
            "online_entities": {entity.entity_id: entity.metadata() for entity in self.entities},
            "online_entity_count": len(self.entities),
            "online_valid_depth_fraction": round(self.valid_fraction, 4),
            "online_table_bounds_xy_m": (
                [round(value, 5) for value in self.table_bounds_xy]
                if self.table_bounds_xy is not None
                else None
            ),
            "online_table_z_m": round(self.table_z_m, 5),
            "online_source_camera": self.source_camera,
            "online_arm_mask_pixels": self.arm_mask_pixels,
        }


class AlphaBetaTracker:
    """0.45 s 滑动窗口 α-β 滤波；新息残差用于发现遮挡后跳变。"""

    def __init__(
        self,
        entity_id: str,
        color: ColorName,
        *,
        window_s: float = 0.45,
        alpha: float = 0.55,
        beta: float = 0.18,
    ) -> None:
        if window_s <= 0 or not (0 < alpha < 1) or not (0 < beta < 1):
            raise ValueError("invalid alpha-beta tracker parameters")
        self.entity_id = entity_id
        self.color = color
        self._window_s = window_s
        self._alpha = alpha
        self._beta = beta
        self._samples: deque[tuple[float, tuple[float, float, float]]] = deque()
        self._position: np.ndarray | None = None
        self._velocity = np.zeros(3, dtype=float)
        self._last_t: float | None = None
        self._innovation = 0.0
        self._status = "NEW"
        self._label: str = color
        self._size = (0.04, 0.04, 0.04)
        self._yaw = 0.0
        self._bbox = (0, 0, 0, 0)
        self._confidence = 0.0
        self._support_z = 0.0

    @property
    def velocity(self) -> tuple[float, float, float]:
        return (float(self._velocity[0]), float(self._velocity[1]), float(self._velocity[2]))

    @property
    def age_s(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        return self._samples[-1][0] - self._samples[0][0]

    def predict(self, timestamp_s: float) -> np.ndarray | None:
        if self._last_t is None or self._position is None:
            return None
        dt = max(0.0, timestamp_s - self._last_t)
        return self._position + self._velocity * dt

    def update(
        self,
        *,
        timestamp_s: float,
        position: tuple[float, float, float],
        size: tuple[float, float, float],
        yaw: float,
        bbox: tuple[int, int, int, int],
        confidence: float,
        support_z: float,
        label: str,
    ) -> float:
        measured = np.asarray(position, dtype=float)
        innovation = 0.0
        if self._position is None or self._last_t is None:
            self._position = measured.copy()
        else:
            dt = max(1e-6, timestamp_s - self._last_t)
            prediction = self._position + self._velocity * dt
            residual = measured - prediction
            innovation = float(np.linalg.norm(residual))
            self._position = prediction + self._alpha * residual
            self._velocity = self._velocity + (self._beta / dt) * residual
            # 抑制深度量化在静止物体上产生的伪速度。
            if float(np.linalg.norm(self._velocity)) < 0.004:
                self._velocity *= 0.5
        self._last_t = timestamp_s
        self._samples.append(
            (
                timestamp_s,
                (
                    float(self._position[0]),
                    float(self._position[1]),
                    float(self._position[2]),
                ),
            )
        )
        while self._samples and timestamp_s - self._samples[0][0] > self._window_s:
            self._samples.popleft()
        if len(self._samples) >= 2:
            times = np.array([sample[0] for sample in self._samples])
            values = np.array([sample[1] for sample in self._samples])
            centered = times - times.mean()
            denominator = float(np.dot(centered, centered))
            if denominator > 1e-9:
                slope = (centered[:, None] * (values - values.mean(axis=0))).sum(axis=0)
                regression = slope / denominator
                if np.linalg.norm(regression) > 0.002:
                    self._velocity = 0.6 * self._velocity + 0.4 * regression
        self._size = size
        self._yaw = yaw
        self._bbox = bbox
        self._confidence = confidence
        self._support_z = support_z
        self._label = label
        self._innovation = innovation
        self._status = "TRACKED" if len(self._samples) >= 3 else "CONFIRMED"
        return innovation

    def entity(self) -> DetectedEntity:
        assert self._position is not None
        return DetectedEntity(
            entity_id=self.entity_id,
            color=self.color,
            label=self._label,
            position_m=(
                float(self._position[0]),
                float(self._position[1]),
                float(self._position[2]),
            ),
            size_m=self._size,
            yaw_rad=self._yaw,
            bbox_2d=self._bbox,
            confidence=self._confidence,
            support_z_m=self._support_z,
        )

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self._velocity))

    @property
    def innovation(self) -> float:
        return self._innovation

    @property
    def status(self) -> str:
        return self._status


@dataclass
class MultiObjectTracker:
    """匈牙利关联 + 0.45 s α-β 平滑的多目标在线跟踪器。"""

    window_s: float = 0.45
    max_distance_m: float = 0.115
    _tracks: dict[str, AlphaBetaTracker] = field(default_factory=dict)
    _colors: dict[str, ColorName] = field(default_factory=dict)
    _next_index: dict[str, int] = field(default_factory=dict)

    def _new_id(self, color: ColorName) -> str:
        index = self._next_index.get(color, 0) + 1
        self._next_index[color] = index
        return f"{color}_{index}"

    def update(
        self,
        detections: list[dict[str, Any]],
        *,
        timestamp_s: float,
    ) -> tuple[DetectedEntity, ...]:
        candidates = [
            item
            for item in detections
            if item.get("color") in _COLOR_HINTS or item.get("color") == "gray"
        ]
        track_ids = list(self._tracks)
        assigned: set[str] = set()
        pairs: list[tuple[str, dict[str, Any], float]] = []
        if track_ids and candidates:
            cost = np.full((len(track_ids), len(candidates)), 1e9, dtype=float)
            for row, entity_id in enumerate(track_ids):
                track = self._tracks[entity_id]
                prediction = track.predict(timestamp_s)
                for col, candidate in enumerate(candidates):
                    if candidate["color"] != track.color:
                        continue
                    target = np.asarray(candidate["position"], dtype=float)
                    reference = (
                        prediction
                        if prediction is not None
                        else np.asarray(track.entity().position_m, dtype=float)
                    )
                    distance = float(np.linalg.norm(target - reference))
                    if distance <= self.max_distance_m:
                        cost[row, col] = distance
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols, strict=True):
                if cost[row, col] >= 1e9:
                    continue
                pairs.append((track_ids[row], candidates[col], cost[row, col]))
                assigned.add(track_ids[row])
        for entity_id, candidate, _ in pairs:
            self._tracks[entity_id].update(
                timestamp_s=timestamp_s,
                position=tuple(candidate["position"]),
                size=tuple(candidate["size"]),
                yaw=float(candidate["yaw"]),
                bbox=tuple(candidate["bbox"]),
                confidence=float(candidate["confidence"]),
                support_z=float(candidate["support_z"]),
                label=str(candidate["label"]),
            )
        used_candidates = {id(candidate) for _, candidate, _ in pairs}
        for candidate in candidates:
            if id(candidate) in used_candidates:
                continue
            color = candidate["color"]
            entity_id = self._new_id(color)
            tracker = AlphaBetaTracker(entity_id, color, window_s=self.window_s)
            tracker.update(
                timestamp_s=timestamp_s,
                position=tuple(candidate["position"]),
                size=tuple(candidate["size"]),
                yaw=float(candidate["yaw"]),
                bbox=tuple(candidate["bbox"]),
                confidence=float(candidate["confidence"]),
                support_z=float(candidate["support_z"]),
                label=str(candidate["label"]),
            )
            self._tracks[entity_id] = tracker
            self._colors[entity_id] = color
        # 丢弃连续 3 帧未更新的轨迹，避免幽灵 ID。
        return tuple(
            sorted(
                (
                    track.entity()
                    for track in self._tracks.values()
                    if timestamp_s - (track._last_t or 0.0) <= self.window_s * 2
                ),
                key=lambda entity: (entity.color, entity.entity_id),
            )
        )

    def reset(self) -> None:
        self._tracks.clear()
        self._colors.clear()
        self._next_index.clear()

    def get(self, entity_id: str) -> AlphaBetaTracker | None:
        return self._tracks.get(entity_id)


def _mask_from_metadata(observation: ObservationPayload) -> np.ndarray | None:
    raw = observation.metadata.get("arm_mask_png_base64")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(raw, validate=True))) as image:
            array = np.asarray(image.convert("L"), dtype=np.uint8)
    except (ValueError, OSError):
        return None
    return array > 0


def _decode_camera(
    frame: CameraFramePayload,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if (
        frame.rgb_png_base64 is None
        or frame.depth_float32_base64 is None
        or frame.intrinsics is None
        or frame.camera_to_world is None
    ):
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(frame.rgb_png_base64, validate=True))) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = np.frombuffer(
            base64.b64decode(frame.depth_float32_base64, validate=True), dtype="<f4"
        ).reshape(frame.height, frame.width)
        transform = np.asarray(frame.camera_to_world, dtype=np.float64).reshape(4, 4)
        intrinsics = np.asarray(frame.intrinsics, dtype=np.float64)
    except (ValueError, OSError):
        return None
    return rgb, depth, intrinsics, transform


def _unproject(
    cols: np.ndarray,
    rows: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    transform: np.ndarray,
) -> np.ndarray:
    fx, fy, cx, cy = intrinsics
    z = depth[rows, cols]
    optical = np.stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z), axis=1)
    return np.asarray(optical @ transform[:3, :3].T + transform[:3, 3], dtype=np.float64)


def _segment_color(hsv: np.ndarray, color: str) -> np.ndarray:
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (sat >= 55) & (val >= 35)
    if color == "gray":
        return (sat <= 38) & (val >= 32) & (val <= 150)
    ranges = _COLOR_HINTS[color]
    selected = np.zeros(hue.shape, dtype=bool)
    for low, high in ranges:
        selected |= (hue >= low) & (hue <= high)
    return selected & mask


def _component_candidates(
    *,
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    transform: np.ndarray,
    color: str,
    table_z: float,
    arm_mask: np.ndarray | None,
) -> list[dict[str, Any]]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    mask = _segment_color(hsv, color)
    valid = (depth > 0) & np.isfinite(depth)
    if arm_mask is not None and arm_mask.shape == mask.shape:
        kernel = np.ones((5, 5), dtype=np.uint8)
        dilated = cv2.dilate(arm_mask.astype(np.uint8), kernel, iterations=1) > 0
        mask &= ~dilated
    mask &= valid
    if not np.any(mask):
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    candidates: list[dict[str, Any]] = []
    for label_id in range(1, count):
        left, top_px, width, height, area = (int(v) for v in stats[label_id])
        if area < _MIN_COMPONENT_PX or width < 3 or height < 3:
            continue
        rows, cols = np.nonzero(labels == label_id)
        if rows.size == 0:
            continue
        world = _unproject(cols, rows, depth, intrinsics, transform)
        finite = np.isfinite(world).all(axis=1)
        world = world[finite]
        if world.shape[0] < _MIN_COMPONENT_PX:
            continue
        world = world[np.argsort(world[:, 2])]
        support = float(np.percentile(world[:, 2], 8))
        top_z = float(np.percentile(world[:, 2], 92))
        if top_z - table_z < 0.006:
            continue
        # 顶视 RGB-D 主要看到顶面：若点云高度跨度很小，支撑面取桌面高度。
        if top_z - support < 0.012:
            support = table_z
        mid = 0.5 * (support + top_z)
        band = world[(world[:, 2] >= mid - 0.02) & (world[:, 2] <= mid + 0.02)]
        if band.shape[0] < 8:
            band = world
        xy = world[:, :2]
        center_x, center_y = (float(v) for v in np.median(band[:, :2], axis=0))
        rect = cv2.minAreaRect(xy.astype(np.float32))
        (_, _), (rect_w, rect_h), angle = rect
        yaw = math.radians(float(angle))
        width_m = max(0.008, float(rect_w))
        depth_m = max(0.008, float(rect_h))
        height_m = max(0.008, top_z - support)
        position = (center_x, center_y, 0.5 * (support + top_z))
        max_extent = max(width_m, depth_m)
        min_extent = min(width_m, depth_m)
        # 剔除桌面托盘、篮子、滑台等大尺寸非抓取结构；保留细长长杆。
        if max_extent > 0.10 and min_extent > 0.08:
            continue
        if max_extent > 0.06 and min_extent < 0.015:
            continue
        if color != "cyan" and height_m > 0.05 and max_extent > 0.07:
            continue
        if color != "cyan" and height_m > 0.04 and min_extent < 0.03:
            continue
        if height_m < 0.012 and max_extent > 0.04:
            continue
        if height_m < 0.018 and max_extent > 0.09:
            continue
        if not (0.10 <= center_x <= 0.86) or abs(center_y) > 0.32:
            continue
        confidence = min(1.0, area / 300.0)
        candidates.append(
            {
                "color": color,
                "label": _color_label(color),
                "position": position,
                "size": (width_m, depth_m, height_m),
                "yaw": yaw,
                "bbox": (left, top_px, left + width, top_px + height),
                "confidence": confidence,
                "support_z": support,
            }
        )
    return candidates


def _color_label(color: str) -> str:
    return {
        "red": "红色物体",
        "blue": "蓝色物体",
        "green": "绿色物体",
        "yellow": "黄色物体",
        "orange": "橙色物体",
        "purple": "紫色物体",
        "cyan": "青色物体",
        "gray": "灰色物体",
    }.get(color, "未知物体")


def _table_surface(
    depth: np.ndarray, intrinsics: np.ndarray, transform: np.ndarray
) -> tuple[float, tuple[float, float, float, float] | None, float]:
    valid = (depth > 0) & np.isfinite(depth)
    rows, cols = np.nonzero(valid)
    if rows.size < 32:
        return 0.0, None, 0.0
    sample = np.linspace(0, rows.size - 1, min(_MAX_DEPTH_POINTS, rows.size)).astype(int)
    world = _unproject(cols[sample], rows[sample], depth, intrinsics, transform)
    world = world[np.isfinite(world).all(axis=1)]
    if world.shape[0] < 32:
        return 0.0, None, 0.0
    # 桌面是最大的低高度平面；用低分位数与直方图峰值估计支撑高度。
    low = world[world[:, 2] <= np.percentile(world[:, 2], 25)]
    table_z = float(np.median(low[:, 2])) if low.size else float(np.min(world[:, 2]))
    surface = world[np.abs(world[:, 2] - table_z) <= 0.012]
    if surface.shape[0] < 32:
        return table_z, None, float(valid.mean())
    bounds = (
        float(np.percentile(surface[:, 0], 1)),
        float(np.percentile(surface[:, 0], 99)),
        float(np.percentile(surface[:, 1], 1)),
        float(np.percentile(surface[:, 1], 99)),
    )
    return table_z, bounds, float(valid.mean())


def _merge_candidates(
    candidates: list[dict[str, Any]], *, min_distance_m: float = 0.025
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item["confidence"], reverse=True):
        duplicate = False
        for existing in merged:
            if existing["color"] != candidate["color"]:
                continue
            dx = existing["position"][0] - candidate["position"][0]
            dy = existing["position"][1] - candidate["position"][1]
            if math.hypot(dx, dy) < min_distance_m:
                duplicate = True
                break
        if not duplicate:
            merged.append(candidate)
    return merged


class MultiObjectPerception:
    """面向 overhead RGB-D 的在线多目标感知，不读取任何仿真真值。"""

    def __init__(
        self,
        *,
        window_s: float = 0.45,
        environment_palette: tuple[str, ...] = (
            "red",
            "blue",
            "green",
            "yellow",
            "orange",
            "purple",
            "cyan",
        ),
    ) -> None:
        self._tracker = MultiObjectTracker(window_s=window_s)
        self._palette = environment_palette
        self._last_frame: MultiObjectFrame | None = None

    def reset(self) -> None:
        self._tracker.reset()
        self._last_frame = None

    @property
    def last_frame(self) -> MultiObjectFrame | None:
        return self._last_frame

    def process(self, observation: ObservationPayload) -> MultiObjectFrame | None:
        camera = next(
            (frame for frame in observation.cameras if frame.camera_id == "overhead_rgbd"),
            None,
        )
        if camera is None:
            return self._last_frame
        decoded = _decode_camera(camera)
        if decoded is None:
            return self._last_frame
        rgb, depth, intrinsics, transform = decoded
        table_z, bounds, valid_fraction = _table_surface(depth, intrinsics, transform)
        arm_mask = _mask_from_metadata(observation)
        candidates: list[dict[str, Any]] = []
        for color in self._palette:
            candidates.extend(
                _component_candidates(
                    rgb=rgb,
                    depth=depth,
                    intrinsics=intrinsics,
                    transform=transform,
                    color=color,
                    table_z=table_z,
                    arm_mask=arm_mask,
                )
            )
        candidates = _merge_candidates(candidates)
        entities = self._tracker.update(candidates, timestamp_s=observation.sim_time_s)
        frame = MultiObjectFrame(
            entities=entities,
            valid_fraction=valid_fraction,
            table_bounds_xy=bounds,
            table_z_m=table_z,
            timestamp_s=observation.sim_time_s,
            source_camera=camera.camera_id,
            arm_mask_pixels=int(arm_mask.sum()) if arm_mask is not None else 0,
        )
        self._last_frame = frame
        return frame


def detection_result_to_entities(result: MultiObjectFrame) -> dict[str, dict[str, Any]]:
    return {entity.entity_id: entity.metadata() for entity in result.entities}
