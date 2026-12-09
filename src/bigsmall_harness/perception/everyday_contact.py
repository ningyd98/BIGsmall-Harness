"""Estimate everyday contact geometry from calibrated camera observations."""

from __future__ import annotations

import base64
import io
import math
import re
from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from bigsmall_harness.perception.moka_marker import estimate_moka_markers
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload

Vec3 = tuple[float, float, float]
CupColor = Literal["orange", "cyan"]
SocketId = Literal["slot_a", "slot_b"]
SocketOccupancy = Literal["free", "occupied", "unknown"]

_UP = np.array([0.0, 0.0, 1.0])
_SCENE_FAMILIES = {
    "S-F1": "laptop",
    "S-F1b": "laptop",
    "S-F2": "pour",
    "S-F2b": "pour",
    "S-F3": "socket",
    "S-F3b": "socket",
}
# OpenCV hue units. These bands describe the scene's rendered visual markers.
_HUES = {
    "orange": ((6, 24),),
    "cyan": ((80, 96),),
    "red": ((0, 5), (172, 179)),
    "blue": ((102, 137),),
    "green": ((35, 83),),
    "yellow": ((24, 37),),
    "amber": ((8, 29),),
    "purple": ((138, 167),),
    "bead": ((97, 122),),
}
_CUP_WORDS: dict[CupColor, str] = {
    "orange": r"\borange\b|[橙橘桔]色?",
    "cyan": r"\b(?:cyan|teal)\b|青(?:色|蓝)|蓝绿色|蓝色(?=(?:水|纸)?杯)",
}
_MIN_COMPONENT_PIXELS = 5


@dataclass(frozen=True)
class BeadMetrics:
    """Blue pixels in the visible cup and tabletop regions.

    spill_ratio is the table's share of all visible blue pixels. A missing ratio
    means its image region or denominator could not be measured.
    """

    target_mouth_blue_fraction: float | None
    table_spill_blue_fraction: float | None
    spill_ratio: float | None
    confidence: float


@dataclass(frozen=True)
class SocketFeature:
    socket_id: SocketId | None
    center_m: Vec3
    occupancy: SocketOccupancy
    confidence: float


@dataclass(frozen=True)
class EverydayPerception:
    """World-frame measurements. Missing geometry is represented by None."""

    camera_ids: tuple[str, ...] = ()
    confidence: float = 0.0
    stabilize_m: Vec3 | None = None

    lid_lip_m: Vec3 | None = None
    lid_hinge_m: Vec3 | None = None
    lid_hinge_axis: Vec3 | None = None
    lid_normal: Vec3 | None = None
    lid_angle_deg: float | None = None

    kettle_handle_m: Vec3 | None = None
    kettle_spout_m: Vec3 | None = None
    kettle_spout_direction: Vec3 | None = None
    target_cup_color: CupColor | None = None
    target_cup_mouth_m: Vec3 | None = None
    target_cup_radius_m: float | None = None
    target_cup_normal: Vec3 | None = None
    target_cup_tilt_deg: float | None = None
    beads: BeadMetrics | None = None

    plug_center_m: Vec3 | None = None
    plug_axis: Vec3 | None = None
    plug_top_normal: Vec3 | None = None
    plug_yaw_rad: float | None = None
    free_socket_id: SocketId | None = None
    free_socket_m: Vec3 | None = None
    free_socket_axis: Vec3 | None = None
    occupied_socket_m: Vec3 | None = None
    socket_slots: tuple[SocketFeature, ...] = ()


@dataclass(frozen=True)
class _View:
    frame: CameraFramePayload
    hsv: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    intrinsics: tuple[float, float, float, float]
    transform: np.ndarray

    def points(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy = self.intrinsics
        depth = self.depth[rows, cols]
        optical = np.column_stack(((cols - cx) * depth / fx, (rows - cy) * depth / fy, depth))
        return np.asarray(optical @ self.transform[:3, :3].T + self.transform[:3, 3])

    def project(self, world: np.ndarray) -> np.ndarray | None:
        fx, fy, cx, cy = self.intrinsics
        optical = (world - self.transform[:3, 3]) @ self.transform[:3, :3]
        if np.any(optical[:, 2] <= 0):
            return None
        return np.column_stack(
            (fx * optical[:, 0] / optical[:, 2] + cx, fy * optical[:, 1] / optical[:, 2] + cy)
        )


@dataclass(frozen=True)
class _Component:
    pixels_uv: np.ndarray
    points: np.ndarray
    confidence: float

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.points.mean(axis=0))


def _decode(frame: CameraFramePayload) -> _View | None:
    rgb64 = frame.rgb_png_base64
    depth64 = frame.depth_float32_base64
    intrinsics = frame.intrinsics
    if rgb64 is None or depth64 is None or intrinsics is None or frame.camera_to_world is None:
        return None
    if not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0:
        return None
    try:
        transform = np.asarray(frame.camera_to_world, dtype=float).reshape(4, 4)
        depth = np.frombuffer(base64.b64decode(depth64, validate=True), dtype="<f4").reshape(
            frame.height, frame.width
        )
        with Image.open(io.BytesIO(base64.b64decode(rgb64, validate=True))) as image:
            if image.size != (frame.width, frame.height):
                return None
            rgb = np.asarray(image.convert("RGB"))
    except (ValueError, OSError, Image.DecompressionBombError):
        return None
    rotation = transform[:3, :3]
    if (
        not np.isfinite(transform).all()
        or not np.allclose(transform[3], (0, 0, 0, 1))
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        or np.linalg.det(rotation) <= 0
    ):
        return None
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return None
    return _View(frame, cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), depth, valid, intrinsics, transform)


def _color_mask(
    view: _View, color: str, *, min_saturation: int = 110, min_brightness: int = 45
) -> np.ndarray:
    hue, saturation, brightness = np.moveaxis(view.hsv, 2, 0)
    selected = np.zeros_like(view.valid)
    for lower, upper in _HUES[color]:
        selected |= (hue >= lower) & (hue <= upper)
    return np.asarray(selected & (saturation >= min_saturation) & (brightness >= min_brightness))


def _components(view: _View, color: str) -> list[_Component]:
    mask = _color_mask(view, color, min_saturation=85 if color == "amber" else 110)
    if not np.any(mask):
        return []
    connected = mask.astype(np.uint8)
    if color in {"cyan", "orange"}:
        connected = np.asarray(
            cv2.morphologyEx(connected, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
            dtype=np.uint8,
        )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    components = []
    order = np.argsort(stats[1:count, cv2.CC_STAT_AREA])[::-1] + 1
    for label in order[:8]:
        x, y, width, height, area = stats[label]
        if area < _MIN_COMPONENT_PIXELS:
            break
        crop = np.s_[y : y + height, x : x + width]
        rows, cols = np.nonzero((labels[crop] == label) & mask[crop] & view.valid[crop])
        if rows.size < _MIN_COMPONENT_PIXELS:
            continue
        rows, cols = rows + y, cols + x
        points = view.points(rows, cols)
        confidence = min(1.0, rows.size / 32.0) * min(1.0, rows.size / (0.75 * area))
        components.append(_Component(np.column_stack((cols, rows)), points, confidence))
    return components


def _primary(view: _View, color: str) -> _Component | None:
    return next(iter(_components(view, color)), None)


def _unit(vector: np.ndarray) -> np.ndarray | None:
    length = float(np.linalg.norm(vector))
    return np.asarray(vector / length) if length > 1e-8 else None


def _vec(vector: np.ndarray | None) -> Vec3 | None:
    if vector is None:
        return None
    return float(vector[0]), float(vector[1]), float(vector[2])


def _average(samples: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray | None, float]:
    if not samples:
        return None, 0.0
    # Fuse only mutually nearby measurements of a role. A stray color blob can form its own group.
    neighborhoods = [
        [(other, weight) for other, weight in samples if np.linalg.norm(point - other) <= 0.028]
        for point, _ in samples
    ]
    chosen = max(neighborhoods, key=lambda group: sum(weight for _, weight in group))
    points, weights = zip(*chosen, strict=True)
    return np.average(points, weights=weights, axis=0), max(weights)


def _role_centroid(views: list[_View], color: str) -> tuple[np.ndarray | None, float]:
    candidates = [component for view in views if (component := _primary(view, color))]
    return _average([(component.center, component.confidence) for component in candidates])


def _plane_normal(points: np.ndarray) -> np.ndarray | None:
    if len(points) < 8:
        return None
    centered = points[:: max(1, len(points) // 2500)] - points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    if singular[1] < 0.002 * math.sqrt(len(centered)) or singular[2] > 0.35 * singular[1]:
        return None
    return np.asarray(vectors[-1])


def _hinge(
    groups: list[list[tuple[np.ndarray, float]]], palm: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    if len(groups) != 2:
        return None, None, 0.0
    (first, left_confidence), (second, right_confidence) = [_average(group) for group in groups]
    if first is None or second is None:
        return None, None, 0.0
    delta = second - first
    if np.linalg.norm(delta[:2]) < 0.035 or abs(delta[2]) > 0.015:
        return None, None, 0.0
    pivot = (first + second) / 2.0
    confidence = min(left_confidence, right_confidence)
    axis = _unit(delta)
    if palm is None or axis is None:
        return pivot, None, confidence
    toward_palm = float(np.cross(_UP, axis) @ (palm - pivot))
    if abs(toward_palm) <= 0.012:
        return pivot, None, confidence
    return pivot, axis if toward_palm > 0.0 else -axis, confidence


def _laptop(
    views: list[_View],
    result: EverydayPerception,
    hinge_reference: tuple[Vec3, Vec3] | None,
    *,
    prefer_lid_face: bool,
) -> EverydayPerception:
    lip, lip_confidence = _role_centroid(views, "cyan")
    palm, palm_confidence = _role_centroid(views, "red")
    hinge_groups: list[list[tuple[np.ndarray, float]]] = []
    planes: list[tuple[np.ndarray, np.ndarray, float]] = []
    for view in views:
        if (lid := _primary(view, "orange")) is not None:
            plane = _plane_normal(lid.points)
            if plane is not None:
                planes.append((plane, lid.center, lid.confidence * math.sqrt(len(lid.points))))
        for mark in _components(view, "blue"):
            midpoint = np.median(mark.points, axis=0)
            group = next(
                (group for group in hinge_groups if np.linalg.norm(group[0][0] - midpoint) < 0.025),
                None,
            )
            if group is None:
                hinge_groups.append([(midpoint, mark.confidence)])
            else:
                group.append((midpoint, mark.confidence))

    pivot, axis, hinge_confidence = _hinge(hinge_groups, palm)
    origin, direction = pivot, axis
    if hinge_reference is not None:
        prior_origin, prior_axis = hinge_reference
        if origin is None:
            origin = np.asarray(prior_origin)
        if direction is None:
            direction = np.asarray(prior_axis)

    normal = None
    angle = None
    if origin is not None and direction is not None:
        # The colored lip remains useful when the primary lid plane is edge-on.
        tangent = None
        if lip is not None:
            offset = lip - origin
            tangent = _unit(offset - float(offset @ direction) * direction)
        if planes:
            reference, _, _ = max(planes, key=lambda sample: sample[2])
            agreed = [
                (n if n @ reference > 0 else -n, center, weight)
                for n, center, weight in planes
                if abs(float(n @ reference)) >= 0.97
                and (not prefer_lid_face or abs(float(n @ direction)) < 0.18)
            ]
            if agreed:
                weights = [weight for _, _, weight in agreed]
                normal_fit = np.average([n for n, _, _ in agreed], weights=weights, axis=0)
                support = np.average([center for _, center, _ in agreed], weights=weights, axis=0)
                plane_tangent = _unit(np.cross(normal_fit, direction))
                if plane_tangent is not None:
                    observed_side = lip if lip is not None and not prefer_lid_face else support
                    projected = float(plane_tangent @ (observed_side - origin))
                    if abs(projected) > 0.015:
                        tangent = plane_tangent if projected > 0.0 else -plane_tangent
        closed = _unit(np.cross(_UP, direction))
        if tangent is not None and closed is not None:
            normal = _unit(np.cross(direction, tangent))
            angle = max(0.0, math.degrees(math.atan2(tangent[2], float(tangent @ closed))))
    return replace(
        result,
        confidence=max(lip_confidence, palm_confidence, hinge_confidence),
        stabilize_m=_vec(palm),
        lid_lip_m=_vec(lip),
        lid_hinge_m=_vec(pivot),
        lid_hinge_axis=_vec(axis),
        lid_normal=_vec(normal),
        lid_angle_deg=angle,
    )


@dataclass(frozen=True)
class _Cup:
    center: np.ndarray
    normal: np.ndarray
    radius_m: float
    side: np.ndarray
    confidence: float


def _cup_color(instruction: str) -> CupColor | None:
    colors = [color for color, words in _CUP_WORDS.items() if re.search(words, instruction, re.I)]
    if len(colors) == 1:
        return colors[0]
    targets = [
        color
        for color in colors
        if re.search(
            rf"(?:\binto\s+(?:the\s+)?|倒入\s*|注入\s*|倒进\s*|倒到\s*)(?:{_CUP_WORDS[color]})",
            instruction,
            re.I,
        )
    ]
    return targets[0] if len(targets) == 1 else None


def _fit_cup(view: _View, component: _Component, color: CupColor) -> _Cup | None:
    uv = component.pixels_uv
    seed = np.zeros_like(view.valid, dtype=np.uint8)
    seed[uv[:, 1], uv[:, 0]] = 1
    margin = max(3, math.ceil(0.18 * float(np.ptp(uv, axis=0).max())))
    neighborhood = cv2.dilate(seed, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) != 0
    relaxed = _color_mask(view, color, min_saturation=48, min_brightness=18)
    rows, cols = np.nonzero(neighborhood & relaxed & view.valid)
    points = view.points(rows, cols)
    color_points = component.points[:, :2]
    center_xy = (color_points.min(axis=0) + color_points.max(axis=0)) / 2
    dx, dy = (points[:, :2] - center_xy).T
    sector = (np.arctan2(dy, dx) * (12 / (2 * math.pi)) + 12).astype(int) % 12
    rim = []
    for group in range(12):
        band = points[sector == group]
        if len(band) >= 2:
            rim.append(band[band[:, 2] >= np.quantile(band[:, 2], 0.97) - 0.002].mean(axis=0))
    rim_points = np.asarray(rim)
    # Reject isolated low cup-floor samples where a narrow rim was missed.
    fit = None
    if len(rim_points) >= 8:
        rim_points = rim_points[np.abs(rim_points[:, 2] - np.median(rim_points[:, 2])) < 0.022]
        fit = _cup_circle(rim_points)
    if fit is None:
        # Use the dominant raised color band to recover an arc beside an occluder.
        # Its depth mode discounts sparse same-color reflections at other heights.
        z = points[:, 2]
        raised = z[z >= np.quantile(z, 0.20) + 0.026]
        if len(raised) >= 8:
            bands, counts = np.unique(np.rint(raised / 0.005), return_counts=True)
            height = bands[np.argmax(counts)] * 0.005
            fit = _cup_circle(points[np.abs(z - height) <= 0.010])
    if fit is None:
        return None
    center, normal, outer_radius, visible_arc = fit
    side_points = points[points[:, 1] <= np.quantile(points[:, 1], 0.10)]
    side = np.asarray(side_points.mean(axis=0))
    return _Cup(center, normal, 0.9 * outer_radius, side, component.confidence * visible_arc)


def _cup_circle(
    rim_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    normal = _plane_normal(rim_points)
    if normal is None or abs(normal[2]) < 0.55:
        return None
    if normal[2] < 0:
        normal = -normal
    h = _unit(np.cross([0.0, 1.0, 0.0], normal))
    if h is None:
        return None
    v = np.cross(normal, h)
    origin = rim_points.mean(axis=0)
    x, y = ((rim_points - origin) @ np.column_stack((h, v))).T
    design = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    solution, _, rank, _ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
    if rank != 3:
        return None
    center = origin + solution[0] * h + solution[1] * v
    radii = np.linalg.norm(rim_points - center, axis=1)
    outer_radius = float(np.median(radii))
    if not 0.02 <= outer_radius <= 0.075 or np.std(radii) > 0.22 * outer_radius:
        return None
    azimuth = np.sort(np.arctan2(y - solution[1], x - solution[0]))
    gaps = np.diff(azimuth, append=azimuth[0] + math.tau)
    visible_arc = 1.0 - float(gaps.max()) / math.tau
    if visible_arc < 0.38:
        return None
    return center, normal, outer_radius, visible_arc


def _cup(views: list[_View], color: CupColor) -> _Cup | None:
    candidates = [
        (cup, max(0.25, -float(view.transform[2, 2])))
        for view in views
        if (mark := _primary(view, color)) is not None
        and (cup := _fit_cup(view, mark, color)) is not None
    ]
    if not candidates:
        return None
    best, _ = max(candidates, key=lambda item: item[0].confidence * item[1])
    nearby = [
        (cup, cup.confidence * top_weight)
        for cup, top_weight in candidates
        if np.linalg.norm(cup.center - best.center) <= 0.025
    ]
    weights = [weight for _, weight in nearby]
    center = np.average([cup.center for cup, _ in nearby], axis=0, weights=weights)
    side = np.average([cup.side for cup, _ in nearby], axis=0, weights=weights)
    normal = _unit(np.average([cup.normal for cup, _ in nearby], axis=0, weights=weights))
    radius = float(np.average([cup.radius_m for cup, _ in nearby], weights=weights))
    return _Cup(center, best.normal if normal is None else normal, radius, side, best.confidence)


def _major_axis(points: np.ndarray) -> np.ndarray | None:
    _, singular, vectors = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    if singular[0] < 0.004 * math.sqrt(len(points)) or singular[0] < 1.2 * singular[1]:
        return None
    return np.asarray(vectors[0])


def _spout_stripe(points: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    axis = _major_axis(points)
    if axis is None:
        return None
    delta = points - center
    axial = delta @ axis
    width = float(np.max(np.linalg.norm(delta - np.outer(axial, axis), axis=1)))
    length = float(np.ptp(axial))
    if not max(0.012, 2.7 * width) <= length <= 0.070:
        return None
    return axis, axial


def _spout(
    views: list[_View], handle: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    candidates: list[tuple[np.ndarray, np.ndarray | None, float]] = []
    for view in views:
        for mark in _components(view, "yellow"):
            center = mark.center
            stripe = _spout_stripe(mark.points, center)
            if stripe is None:
                continue
            axis, axial = stripe
            if handle is None or abs(float(axis @ (center - handle))) <= 0.008:
                candidates.append((center, None, mark.confidence))
                continue
            if float(axis @ (center - handle)) < 0.0:
                axis, axial = -axis, -axial
            end = center + np.quantile(axial, 0.94) * axis
            candidates.append((end, axis, mark.confidence))
    tip, confidence = _average([(end, w) for end, _, w in candidates])
    if tip is None:
        return None, None, 0.0
    directions = [
        (axis, w)
        for end, axis, w in candidates
        if axis is not None and np.linalg.norm(end - tip) <= 0.028
    ]
    fused, _ = _average(directions)
    return tip, None if fused is None else _unit(fused), confidence


def track_kettle_spout(
    observation: ObservationPayload, *, predicted_m: Vec3
) -> tuple[Vec3 | None, Vec3 | None, Vec3 | None]:
    """Track the visible stripe tip, forward heading and upward roof normal near a world point."""
    predicted = np.asarray(predicted_m, dtype=float)
    if not np.isfinite(predicted).all():
        return None, None, None
    candidates: list[tuple[float, np.ndarray, np.ndarray, np.ndarray | None]] = []
    roofs: list[tuple[float, np.ndarray]] = []
    for frame in observation.cameras:
        view = _decode(frame)
        if view is None:
            continue
        for cover in _components(view, "purple"):
            distance = float(np.linalg.norm(cover.center - predicted))
            if distance > 0.19 or len(cover.points) < 12:
                continue
            _, singular, axes = np.linalg.svd(cover.points - cover.center, full_matrices=False)
            spread = np.ptp((cover.points - cover.center) @ axes[:2].T, axis=0)
            if min(spread) < 0.038 or singular[-1] > 0.12 * singular[1]:
                continue
            roof = axes[2]
            roofs.append((distance, roof if roof[2] >= 0 else -roof))
        for mark in _components(view, "yellow"):
            center = mark.center
            if np.linalg.norm(center - predicted) > 0.10:
                continue
            stripe = _spout_stripe(mark.points, center)
            if stripe is None:
                continue
            axis, axial = stripe
            positive_tip = center + np.quantile(axial, 0.94) * axis
            negative_tip = center + np.quantile(axial, 0.06) * axis
            positive_error = float(np.linalg.norm(positive_tip - predicted))
            negative_error = float(np.linalg.norm(negative_tip - predicted))
            normal = _plane_normal(mark.points)
            if normal is not None and normal[2] < 0:
                normal = -normal
            if positive_error <= negative_error:
                candidates.append((positive_error, positive_tip, axis, normal))
            else:
                candidates.append((negative_error, negative_tip, -axis, normal))
    roof_normal = min(roofs, key=lambda item: item[0])[1] if roofs else None
    if not candidates:
        return None, None, _vec(roof_normal)
    _, tip, heading, normal = min(candidates, key=lambda match: match[0])
    return _vec(tip), _vec(heading), _vec(roof_normal if roof_normal is not None else normal)


def _polygon_mask(shape: tuple[int, ...], vertices_uv: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    contour = cv2.convexHull(np.rint(vertices_uv).astype(np.int32))
    cv2.fillConvexPoly(mask, contour, 1)
    return np.asarray(mask, dtype=bool)


def _mouth_coverage(view: _View, cup: _Cup, blue: np.ndarray) -> tuple[float | None, float]:
    u = _unit(np.cross([0.0, 1.0, 0.0], cup.normal))
    if u is None:
        return None, 0.0
    v = np.cross(cup.normal, u)
    phase = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    rim = cup.center + cup.radius_m * (np.outer(np.cos(phase), u) + np.outer(np.sin(phase), v))
    polygon = view.project(rim)
    if polygon is None:
        return None, 0.0
    height, width = view.depth.shape
    if (
        np.any(polygon < 0)
        or np.any(polygon[:, 0] > width - 1)
        or np.any(polygon[:, 1] > height - 1)
    ):
        return None, 0.0
    mouth = _polygon_mask(view.depth.shape, polygon)
    area = int(mouth.sum())
    if area < 12:
        return None, 0.0
    rows, cols = np.nonzero(mouth & view.valid)
    points = view.points(rows, cols)
    visible = (points - cup.center) @ cup.normal <= 0.008
    coverage = float(visible.sum() / area)
    if coverage < 0.34:
        return None, 0.0
    return float(np.mean(blue[rows[visible], cols[visible]])), coverage


def _beads(views: list[_View], cups: list[_Cup], target: _Cup | None) -> BeadMetrics | None:
    downward = [view for view in views if view.transform[2, 2] < -0.75]
    if target is None or not downward:
        return None
    view = max(
        downward, key=lambda item: (item.frame.camera_id == "overhead_rgbd", item.valid.sum())
    )
    rows, cols = np.nonzero(view.valid)
    points = view.points(rows, cols)
    z = points[:, 2]
    bins, counts = np.unique(np.rint(z / 0.005), return_counts=True)
    peak = int(np.argmax(counts))
    blue = _color_mask(view, "bead") & view.valid
    target_fraction, coverage = _mouth_coverage(view, target, blue)
    if counts[peak] < 0.14 * view.depth.size or len(cups) < 2:
        if target_fraction is None:
            return None
        return BeadMetrics(target_fraction, None, None, coverage * target.confidence)

    tabletop = bins[peak] * 0.005
    support = np.abs(z - tabletop) <= 0.006
    # Spill requires observed surrounding table, and measured blue depth near its surface.
    support_mask = np.zeros_like(view.valid, dtype=np.uint8)
    support_mask[rows[support], cols[support]] = 1
    near_table = cv2.dilate(support_mask, np.ones((9, 9), np.uint8))[rows, cols] != 0
    in_vessel = np.zeros(z.shape, dtype=bool)
    for cup in cups:
        in_vessel |= np.linalg.norm(points[:, :2] - cup.center[:2], axis=1) <= cup.radius_m / 0.9
    table_workspace = near_table & ~in_vessel & (z <= tabletop + 0.017) & (z >= tabletop - 0.006)
    spill = int(np.count_nonzero(table_workspace & blue[rows, cols]))
    visible_beads = int(blue.sum())
    table_confidence = min(1.0, counts[peak] / (0.4 * view.depth.size))
    confidence = (
        table_confidence
        if target_fraction is None
        else min(table_confidence, coverage * target.confidence)
    )
    return BeadMetrics(
        target_fraction,
        spill / max(1, int(table_workspace.sum())),
        spill / visible_beads if visible_beads >= 5 else None,
        confidence,
    )


def _cup_stabilization(views: list[_View], cup: _Cup) -> np.ndarray:
    marks = []
    for view in views:
        for mark in _components(view, "red"):
            center = mark.center
            if (
                np.linalg.norm(center[:2] - cup.center[:2]) <= cup.radius_m + 0.043
                and center[1] < cup.center[1] - cup.radius_m
                and center[2] <= cup.center[2] - 0.015
            ):
                marks.append((center, mark.confidence))
    foot, _ = _average(marks)
    return cup.side if foot is None else foot


def _pour(views: list[_View], result: EverydayPerception, instruction: str) -> EverydayPerception:
    color = _cup_color(instruction)
    cups = {name: _cup(views, name) for name in _CUP_WORDS}
    target = cups.get(color) if color is not None else None
    handle, handle_confidence = _role_centroid(views, "green")
    spout, direction, spout_confidence = _spout(views, handle)
    tilt = None if target is None else math.degrees(math.acos(np.clip(target.normal[2], -1, 1)))
    return replace(
        result,
        confidence=max(
            handle_confidence, spout_confidence, 0.0 if target is None else target.confidence
        ),
        stabilize_m=None if target is None else _vec(_cup_stabilization(views, target)),
        kettle_handle_m=_vec(handle),
        kettle_spout_m=_vec(spout),
        kettle_spout_direction=_vec(direction),
        target_cup_color=color,
        target_cup_mouth_m=None if target is None else _vec(target.center),
        target_cup_radius_m=None if target is None else target.radius_m,
        target_cup_normal=None if target is None else _vec(target.normal),
        target_cup_tilt_deg=tilt,
        beads=_beads(views, [cup for cup in cups.values() if cup is not None], target),
    )


def _moka_positions(
    observation: ObservationPayload, views: list[_View]
) -> dict[int, list[np.ndarray]]:
    if not views:
        return {}
    frames = {view.frame.camera_id: view for view in views}
    try:
        moka = estimate_moka_markers(
            observation.model_copy(update={"cameras": tuple(view.frame for view in views)})
        )
    except np.linalg.LinAlgError:
        # Parallel or coincident observations cannot be triangulated.
        return {}
    positions: dict[int, list[np.ndarray]] = {}
    for marker in moka.markers:
        if (
            len(set(marker.views)) >= 2
            and marker.confidence >= 0.12
            and marker.reprojection_error_px <= 5.0
            and np.isfinite(marker.position_m).all()
        ):
            positions.setdefault(marker.marker_id, []).append(np.asarray(marker.position_m))
    # A small wrist marker can have reliable local depth before it resolves in a second view.
    for detection in sorted(moka.detections, key=lambda mark: mark.confidence, reverse=True):
        view = frames[detection.camera_id]
        center_u, center_v = int(round(detection.u)), int(round(detection.v))
        pad = max(1, int(0.35 * detection.radius_px))
        left, top = max(0, center_u - pad), max(0, center_v - pad)
        rows, cols = np.nonzero(view.valid[top : center_v + pad + 1, left : center_u + pad + 1])
        if len(rows) >= 3:
            points = view.points(rows + top, cols + left)
            positions.setdefault(detection.marker_id, []).append(np.median(points, axis=0))
    return positions


def _nearby_marker(
    samples: list[np.ndarray], point: np.ndarray, tolerance_m: float
) -> np.ndarray | None:
    return next(
        (sample for sample in samples if np.linalg.norm(sample - point) <= tolerance_m), None
    )


def _plug_face(
    view: _View, green: _Component, purple: _Component, cue: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    normal = _plane_normal(purple.points)
    if normal is None:
        return None
    if normal @ (view.transform[:3, 3] - cue) < 0:
        normal = -normal
    # The purple patch belongs to the top face, so it separates that face from a visible green side.
    origin = purple.center
    offset = green.points - origin
    points = np.concatenate((green.points[np.abs(offset @ normal) <= 0.003], purple.points))
    if len(points) < 12:
        return None
    heading = _unit(cue - green.center - ((cue - green.center) @ normal) * normal)
    if heading is None:
        return None
    across = np.cross(normal, heading)
    basis = np.column_stack((heading, across))
    xy = np.asarray((points - origin) @ basis, dtype=np.float32)
    rectangle = cv2.minAreaRect(xy)
    (a, b) = rectangle[1]
    if min(a, b) < 0.010:
        return None
    center = origin + basis @ np.asarray(rectangle[0])
    direction = _major_axis(xy)
    offset_to_cue = cue - center
    axis = _unit(
        offset_to_cue - (offset_to_cue @ normal) * normal
        if direction is None
        else basis @ direction
    )
    if axis is None:
        return None
    return center, axis if axis @ (cue - center) > 0 else -axis, normal


def _plug(
    views: list[_View], marker_samples: list[np.ndarray]
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
    centers: list[tuple[np.ndarray, float]] = []
    axes: list[tuple[np.ndarray, float]] = []
    tops: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for view in views:
        green = _primary(view, "green")
        if green is None:
            continue
        purple = _primary(view, "purple")
        points = green.points
        cue = None
        if purple is not None and np.linalg.norm(purple.center - green.center) <= 0.04:
            moka = _nearby_marker(marker_samples, purple.center, 0.018)
            cue = purple.center if moka is None else moka
            face = _plug_face(view, green, purple, cue)
            if face is not None:
                tops.append((*face, green.confidence))
                continue
            points = np.concatenate((points, purple.points))
        center = points.mean(axis=0)
        centers.append((center, green.confidence))
        axis = _major_axis(points)
        if cue is not None:
            if axis is None:
                axis = _unit(cue - center)
            elif float(axis @ (cue - center)) < 0:
                axis = -axis
        elif axis is not None and (axis[0] < 0 or (axis[0] == 0 and axis[1] < 0)):
            # Either direction of the symmetric prong pair is admissible without the mark.
            axis = -axis
        if axis is not None:
            axes.append((axis, green.confidence))
    normal = None
    if tops:
        centers = [(position, confidence) for position, _, _, confidence in tops]
        axes = [(heading, confidence) for _, heading, _, confidence in tops]
        normal, _ = _average([(direction, confidence) for _, _, direction, confidence in tops])
    fused_center, confidence = _average(centers)
    fused_axis, _ = _average(axes)
    return (
        fused_center,
        None if fused_axis is None else _unit(fused_axis),
        None if normal is None else _unit(normal),
        confidence,
    )


@dataclass(frozen=True)
class _Slot:
    center: np.ndarray
    occupancy: SocketOccupancy
    confidence: float


def _slot(view: _View, amber: _Component) -> _Slot | None:
    (x, y), (a, b), _ = cv2.minAreaRect(amber.points[:, :2].astype(np.float32))
    if not 0.016 <= min(a, b) <= max(a, b) <= 0.10:
        return None
    center = np.array([x, y, np.quantile(amber.points[:, 2], 0.75)])
    box = cv2.minAreaRect(amber.pixels_uv.astype(np.float32))
    vertices = cv2.boxPoints(box)
    middle = vertices.mean(axis=0)
    interior = _polygon_mask(view.depth.shape, middle + 0.63 * (vertices - middle))
    rows, cols = np.nonzero(interior & view.valid)
    if len(rows) < max(7, 0.45 * interior.sum()):
        return _Slot(center, "unknown", amber.confidence * 0.5)
    hue, sat, val = view.hsv[rows, cols].T
    offset = view.points(rows, cols) - center
    height = offset[:, 2]
    recessed = (sat <= 85) & (height <= -0.003) & ((val <= 85) | (height <= -0.010))
    raised_gray = (sat <= 60) & (val >= 50) & (height >= 0.004)
    dark_ratio = float(recessed.mean())
    gray_ratio = float(raised_gray.mean())
    if gray_ratio >= 0.22 and dark_ratio < 0.22:
        return _Slot(center, "occupied", amber.confidence)
    # A centered yellow dot is exposed on the deck only while the collar is free.
    # Pair it with actual recessed depth, since the two small holes can span only a few pixels.
    dot = (
        (hue >= 21)
        & (hue <= 35)
        & (sat >= 110)
        & (val >= 135)
        & (np.abs(height) <= 0.004)
        & (np.linalg.norm(offset[:, :2], axis=1) <= 0.009)
    )
    if np.count_nonzero(recessed) >= 2 and (dark_ratio >= 0.055 or dot.any()) and gray_ratio < 0.12:
        return _Slot(center, "free", amber.confidence)
    return _Slot(center, "unknown", amber.confidence * 0.5)


def _slot_candidates(views: list[_View], deck_mark: np.ndarray | None) -> list[_Slot]:
    clusters: list[list[_Slot]] = []
    for view in views:
        for amber in _components(view, "amber"):
            slot = _slot(view, amber)
            if slot is None:
                continue
            # A collar belongs at the observed deck height. Wrist parts can share its hue.
            if deck_mark is not None and abs(float(slot.center[2] - deck_mark[2])) > 0.045:
                continue
            nearby = next(
                (
                    cluster
                    for cluster in clusters
                    if np.linalg.norm(cluster[0].center - slot.center) <= 0.028
                ),
                None,
            )
            if nearby is None:
                clusters.append([slot])
            else:
                nearby.append(slot)
    detections = []
    for cluster in clusters:
        best = max(cluster, key=lambda slot: slot.confidence)
        positions = [slot.center for slot in cluster]
        weights = [slot.confidence for slot in cluster]
        center = np.average(positions, weights=weights, axis=0)
        supported = {slot.occupancy for slot in cluster if slot.occupancy != "unknown"}
        occupancy: SocketOccupancy = next(iter(supported)) if len(supported) == 1 else "unknown"
        detections.append(_Slot(center, occupancy, best.confidence))
    return sorted(detections, key=lambda slot: slot.confidence, reverse=True)


def _socket(
    views: list[_View], observation: ObservationPayload, result: EverydayPerception
) -> EverydayPerception:
    moka = _moka_positions(observation, views)
    plug, plug_axis, plug_normal, plug_confidence = _plug(views, moka.get(1, []))
    palm, palm_confidence = _role_centroid(views, "red")
    slots = _slot_candidates(views, palm)
    ids: tuple[SocketId | None, ...] = (None,) * len(slots)
    axis = None
    if len(slots) == 2:
        delta = slots[1].center - slots[0].center
        delta[2] = 0.0
        axis = _unit(delta)
        if axis is not None and palm is not None:
            midpoint = (slots[0].center + slots[1].center) / 2
            side = float(np.cross(_UP, axis) @ (palm - midpoint))
            if abs(side) > 0.008:
                ids = ("slot_a", "slot_b") if side < 0 else ("slot_b", "slot_a")
                if side > 0:
                    axis = -axis

    features = []
    for socket_id, slot in zip(ids, slots, strict=True):
        center = slot.center
        if slot.occupancy == "free":
            cue = _nearby_marker(moka.get(2, []), center, 0.012)
            if cue is not None:
                center = np.array([cue[0], cue[1], center[2]])
        features.append(
            SocketFeature(
                socket_id,
                (float(center[0]), float(center[1]), float(center[2])),
                slot.occupancy,
                slot.confidence,
            )
        )
    free = [slot for slot in features if slot.occupancy == "free"]
    occupied = [slot for slot in features if slot.occupancy == "occupied"]
    free_socket = free[0] if len(free) == 1 else None
    return replace(
        result,
        confidence=max(
            plug_confidence, palm_confidence, max((slot.confidence for slot in slots), default=0.0)
        ),
        stabilize_m=_vec(palm),
        plug_center_m=_vec(plug),
        plug_axis=_vec(plug_axis),
        plug_top_normal=_vec(plug_normal),
        plug_yaw_rad=None if plug_axis is None else math.atan2(plug_axis[1], plug_axis[0]),
        free_socket_id=None if free_socket is None else free_socket.socket_id,
        free_socket_m=None if free_socket is None else free_socket.center_m,
        free_socket_axis=_vec(axis) if free_socket is not None else None,
        occupied_socket_m=occupied[0].center_m if len(occupied) == 1 else None,
        socket_slots=tuple(features),
    )


def perceive_everyday(
    observation: ObservationPayload,
    scene_id: str,
    *,
    instruction: str,
    hinge_reference: tuple[Vec3, Vec3] | None = None,
) -> EverydayPerception:
    """Reconstruct the specified scene family from its visible color and depth features."""
    family = _SCENE_FAMILIES.get(scene_id)
    if family is None:
        return EverydayPerception()
    cameras = {camera.camera_id: camera for camera in observation.cameras}
    views = [view for camera in cameras.values() if (view := _decode(camera)) is not None]
    result = EverydayPerception(camera_ids=tuple(view.frame.camera_id for view in views))
    if family == "laptop":
        return _laptop(views, result, hinge_reference, prefer_lid_face=scene_id == "S-F1b")
    if family == "pour":
        return _pour(views, result, instruction)
    return _socket(views, observation, result)
