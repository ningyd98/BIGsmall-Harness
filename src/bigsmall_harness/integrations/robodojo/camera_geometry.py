"""Gemini_345Lg pinhole and RGB overlays in the unmodified 640 x 480 image frame."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def annotate_camera(rgb: np.ndarray, camera_name: str, *, width: int = 512) -> Image.Image:
    """Render sparse normalized head coordinates or a wrist image-frame reticle."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected native 480 x 640 HWC uint8 RGB")
    # Draw head labels at delivery resolution. Wrist reticles use the original 512 px template.
    size = (width, width * 3 // 4)
    canvas = size if camera_name == "cam_head" else (512, 384)
    image = Image.fromarray(rgb).resize(canvas, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    ink = (245, 235, 90)
    font = ImageFont.load_default(size=14) if camera_name == "cam_head" else None

    def label(x: int, y: int, value: str, anchor: str | None = None) -> None:
        draw.text(
            (x, y), value, font=font, anchor=anchor, fill=ink, stroke_width=1, stroke_fill="black"
        )

    if camera_name == "cam_head":
        for i in range(5):
            x, y = round((image.width - 1) * i / 4), round((image.height - 1) * i / 4)
            text = str(i * 250)
            half = math.ceil(draw.textlength(text, font=font) / 2) + 2
            cx = max(half, min(x, image.width - half))
            label(cx, 2, text, "mt")
            if i:
                label(2, min(y, image.height - 10), text, "lm")
            if i in (0, 4):
                continue
            for j in range(1, 4):
                py = round((image.height - 1) * j / 4)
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
        image = image.resize(size, Image.Resampling.LANCZOS)
    else:
        raise ValueError("unknown camera")
    return image
