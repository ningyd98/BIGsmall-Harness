"""Gemini_345Lg pinhole and RGB overlays in the unmodified 640 x 480 image frame."""

import math

import numpy as np
from PIL import Image, ImageDraw

# RoboDojo env_cfg/camera/template.py and CameraManager.get_camera_intrinsics().
_FOCAL = 640 * 10.0 / 22.212
_SIN = math.sin(math.radians(30))
_COS = math.cos(math.radians(30))


def pixel_to_table_xyz(u: float, v: float, plane_z: float = 0.76) -> tuple[float, float, float]:
    """Intersect a forward image ray with an environment-frame horizontal plane."""
    dx, down = (u - 320) / _FOCAL, (v - 240) / _FOCAL
    # USD forward is local -Z, image down is local -Y; mount rotates about X.
    dy, dz = _SIN - down * _COS, -_COS - down * _SIN
    if abs(dz) < 1e-9:
        raise ValueError("image ray is parallel to plane")
    distance = (plane_z - 1.308) / dz
    if distance <= 0 or not all(map(math.isfinite, (distance, dx, dy))):
        raise ValueError("plane is outside the forward camera ray")
    return dx * distance, -0.41 + dy * distance, plane_z


def world_xyz_to_pixel(x: float, y: float, z: float) -> tuple[float, float]:
    """Project environment-frame metres to native head-camera pixels."""
    dy, dz = y + 0.41, z - 1.308
    depth = _SIN * dy - _COS * dz
    if depth <= 0 or not all(map(math.isfinite, (x, y, z))):
        raise ValueError("point is outside the forward camera half-space")
    return float(320 + _FOCAL * x / depth), float(240 - _FOCAL * (_COS * dy + _SIN * dz) / depth)


def annotate_camera(rgb: np.ndarray, camera_name: str) -> Image.Image:
    """Render sparse normalized head coordinates or a wrist image-frame reticle."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected native 480 x 640 HWC uint8 RGB")
    image = Image.fromarray(rgb).resize((512, 384), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    ink = (245, 235, 90)

    def label(x: int, y: int, value: str) -> None:
        draw.text((x, y), value, fill=ink, stroke_width=1, stroke_fill="black")

    if camera_name == "cam_head":
        for i in range(6):
            x, y = round(511 * i / 5), round(383 * i / 5)
            label(min(x + 1, 480), 0, str(i * 200))
            if i:
                label(0, min(y, 369), str(i * 200))
            for j in range(1, 5):
                py = round(383 * j / 5)
                draw.line((x - 3, py, x + 3, py), fill=ink)
                draw.line((x, py - 3, x, py + 3), fill=ink)
    elif camera_name in {"cam_left_wrist", "cam_right_wrist"}:
        for x in (192, 256, 320):
            for y in (144, 192, 240):
                draw.line((x - 6, y, x + 6, y), fill=ink)
                draw.line((x, y - 6, x, y + 6), fill=ink)
        label(220, 116, "^ image front")
        label(217, 250, "v image back")
        label(153, 185, "< L")
        label(330, 185, "R >")
    else:
        raise ValueError("unknown camera")
    return image
