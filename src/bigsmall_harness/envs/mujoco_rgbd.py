"""Online geometry from the tabletop camera's registered color and depth."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from bigsmall_harness.schemas import CameraFramePayload


@dataclass(frozen=True)
class GoalMeasurement:
    center: tuple[float, float, float] | None = None
    pixels: int = 0
    geometric_error_bound_m: float = 0.05


@dataclass(frozen=True)
class TableSurfaceMeasurement:
    center: tuple[float, float, float] | None = None
    bounds_xy: tuple[float, float, float, float] | None = None
    pixels: int = 0
    surface_z_m: float = 0.0


def perturb_depth(
    encoded_depth: str, rng: np.random.Generator, std_m: float, missing_fraction: float
) -> str:
    """Apply sensor noise to valid depth and mark dropped pixels with the zero sentinel."""
    depth = np.frombuffer(base64.b64decode(encoded_depth), dtype="<f4").copy()
    if std_m > 0.0:
        valid = depth > 0
        depth[valid] = np.maximum(0.0, depth[valid] + rng.normal(0.0, std_m, int(valid.sum())))
    if missing_fraction > 0.0:
        depth[rng.random(depth.size) < missing_fraction] = 0.0
    return base64.b64encode(depth.tobytes()).decode("ascii")


def _decode_rgbd(
    frame: CameraFramePayload,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], np.ndarray] | None:
    if (
        frame.rgb_png_base64 is None
        or frame.depth_float32_base64 is None
        or frame.intrinsics is None
        or frame.camera_to_world is None
    ):
        return None
    with Image.open(io.BytesIO(base64.b64decode(frame.rgb_png_base64))) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    depth = np.frombuffer(base64.b64decode(frame.depth_float32_base64), dtype="<f4").reshape(
        frame.height, frame.width
    )
    transform = np.asarray(frame.camera_to_world, dtype=np.float64).reshape(4, 4)
    return rgb, depth, frame.intrinsics, transform


def measure_goal(frame: CameraFramePayload) -> GoalMeasurement:
    """Project green surface pixels inside the calibrated tabletop height band."""
    decoded = _decode_rgbd(frame)
    if decoded is None:
        return GoalMeasurement()
    rgb, depth, intrinsics, transform = decoded
    red, green, blue = rgb.transpose(2, 0, 1)
    green_pixels = (green >= 55) & (green - red >= 28) & (green - blue >= 20)
    rows, cols = np.nonzero(green_pixels & (depth > 0) & np.isfinite(depth))
    if rows.size == 0:
        return GoalMeasurement()
    z = depth[rows, cols]
    fx, fy, cx, cy = intrinsics
    optical = np.stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z), axis=1)
    world = optical @ transform[:3, :3].T + transform[:3, 3]
    table_points = world[(world[:, 2] >= -0.02) & (world[:, 2] <= 0.035)]
    pixels = len(table_points)
    if pixels < 4:
        return GoalMeasurement(pixels=pixels)
    center_x, center_y, center_z = table_points.mean(axis=0)
    support_height = table_points[:, 2]
    height_mad = float(np.median(np.abs(support_height - np.median(support_height))))
    green_pixel_count = int(np.count_nonzero(green_pixels))
    return GoalMeasurement(
        center=(float(center_x), float(center_y), float(center_z)),
        pixels=pixels,
        geometric_error_bound_m=geometric_error_bound_m(
            green_pixel_count, pixels / green_pixel_count, height_mad
        ),
    )


def measure_table_surface(frame: CameraFramePayload) -> TableSurfaceMeasurement:
    """Estimate tabletop center and XY bounds purely from online RGB-D pixels."""
    decoded = _decode_rgbd(frame)
    if decoded is None:
        return TableSurfaceMeasurement()
    rgb, depth, intrinsics, transform = decoded
    visible_surface = (rgb.max(axis=2) >= 40) & (depth > 0) & np.isfinite(depth)
    rows, cols = np.nonzero(visible_surface)
    if rows.size < 64:
        return TableSurfaceMeasurement(pixels=int(rows.size))
    z = depth[rows, cols]
    fx, fy, cx, cy = intrinsics
    optical = np.stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z), axis=1)
    world = optical @ transform[:3, :3].T + transform[:3, 3]
    table_points = world[(world[:, 2] >= -0.02) & (world[:, 2] <= 0.035)]
    pixels = len(table_points)
    if pixels < 64:
        return TableSurfaceMeasurement(pixels=pixels)
    x_min, x_max = (float(v) for v in np.percentile(table_points[:, 0], [1, 99]))
    y_min, y_max = (float(v) for v in np.percentile(table_points[:, 1], [1, 99]))
    surface_z = float(np.median(table_points[:, 2]))
    center = (0.5 * (x_min + x_max), 0.5 * (y_min + y_max), surface_z)
    return TableSurfaceMeasurement(
        center=center,
        bounds_xy=(x_min, x_max, y_min, y_max),
        pixels=pixels,
        surface_z_m=surface_z,
    )


def unproject_image_uv(
    frame: CameraFramePayload,
    u: float,
    v: float,
    *,
    fallback_z_m: float = 0.0,
) -> tuple[float, float, float] | None:
    """Unproject normalized image coordinates (u left->right, v top->bottom) onto the table."""
    if (
        frame.intrinsics is None
        or frame.camera_to_world is None
        or not (math.isfinite(u) and math.isfinite(v) and 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0)
    ):
        return None
    fx, fy, cx, cy = frame.intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return None
    col = u * max(1, frame.width - 1)
    row = v * max(1, frame.height - 1)
    transform = np.asarray(frame.camera_to_world, dtype=np.float64).reshape(4, 4)
    rotation = transform[:3, :3]
    origin = transform[:3, 3]
    ray_cam = np.array([(col - cx) / fx, (row - cy) / fy, 1.0], dtype=np.float64)

    if frame.depth_float32_base64 is not None:
        depth = np.frombuffer(base64.b64decode(frame.depth_float32_base64), dtype="<f4").reshape(
            frame.height, frame.width
        )
        r0 = max(0, int(round(row)) - 2)
        r1 = min(frame.height, int(round(row)) + 3)
        c0 = max(0, int(round(col)) - 2)
        c1 = min(frame.width, int(round(col)) + 3)
        patch = depth[r0:r1, c0:c1]
        valid = patch[(patch > 0) & np.isfinite(patch)]
        if valid.size > 0:
            z_depth = float(np.median(valid))
            point = rotation @ (ray_cam * z_depth) + origin
            if -0.025 <= float(point[2]) <= 0.04:
                return (float(point[0]), float(point[1]), float(point[2]))

    ray_world = rotation @ ray_cam
    if abs(float(ray_world[2])) < 1e-6:
        return None
    scale = (fallback_z_m - float(origin[2])) / float(ray_world[2])
    if scale <= 0.0 or not math.isfinite(scale):
        return None
    point = origin + scale * ray_world
    return (float(point[0]), float(point[1]), float(fallback_z_m))


def geometric_error_bound_m(pixels: int, valid_fraction: float, depth_mad_m: float) -> float:
    """Bound quantization, uncertain median depth, and correlated depth dispersion."""
    if pixels == 0 or valid_fraction < 0.5:
        return 0.05
    valid_pixels = pixels * valid_fraction
    depth_sigma_m = 1.4826 * depth_mad_m
    median_error_m = 2.46 * depth_sigma_m / math.sqrt(valid_pixels)
    correlated_error_m = 1.5 * depth_sigma_m
    return (0.0025 + median_error_m + correlated_error_m) / math.sqrt(valid_fraction)
