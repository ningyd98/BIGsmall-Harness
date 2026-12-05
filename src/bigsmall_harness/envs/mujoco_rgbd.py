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


def measure_goal(frame: CameraFramePayload) -> GoalMeasurement:
    """Project green surface pixels inside the calibrated tabletop height band."""
    if (
        frame.rgb_png_base64 is None
        or frame.depth_float32_base64 is None
        or frame.intrinsics is None
        or frame.camera_to_world is None
    ):
        return GoalMeasurement()
    with Image.open(io.BytesIO(base64.b64decode(frame.rgb_png_base64))) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    depth = np.frombuffer(base64.b64decode(frame.depth_float32_base64), dtype="<f4").reshape(
        frame.height, frame.width
    )
    green_pixels = (green >= 55) & (green - red >= 28) & (green - blue >= 20)
    rows, cols = np.nonzero(green_pixels & (depth > 0) & np.isfinite(depth))
    if rows.size == 0:
        return GoalMeasurement()
    z = depth[rows, cols]
    fx, fy, cx, cy = frame.intrinsics
    optical = np.stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z), axis=1)
    transform = np.asarray(frame.camera_to_world).reshape(4, 4)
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


def geometric_error_bound_m(pixels: int, valid_fraction: float, depth_mad_m: float) -> float:
    """Bound quantization, uncertain median depth, and correlated depth dispersion."""
    if pixels == 0 or valid_fraction < 0.5:
        return 0.05
    valid_pixels = pixels * valid_fraction
    depth_sigma_m = 1.4826 * depth_mad_m
    median_error_m = 2.46 * depth_sigma_m / math.sqrt(valid_pixels)
    correlated_error_m = 1.5 * depth_sigma_m
    return (0.0025 + median_error_m + correlated_error_m) / math.sqrt(valid_fraction)
