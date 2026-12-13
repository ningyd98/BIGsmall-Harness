"""Head-camera candidates and URDF-based wrist reticle. Native RGB pixels only."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .camera_geometry import pixel_to_table_xyz
from .direct_eef import TABLE_SURFACE_Z

FOCAL = 640 * 13 / 20.955


@dataclass(frozen=True)
class Patch:
    color: str
    u: int
    v: int
    width: int
    height: int
    area: float

    def grid(self) -> tuple[int, int]:
        return round(self.u * 1000 / 639), round(self.v * 1000 / 479)

    def radius(self, z: float) -> float:
        a, b = (pixel_to_table_xyz(self.u + du, self.v, z) for du in (0, self.width / 2))
        return math.dist(a, b)


def masks_by_color(rgb: np.ndarray) -> dict[str, np.ndarray]:
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    colorful = (v > 85) & (s > 75)
    return {
        "white": (s < 37) & (v > 194),
        "red": ((h < 6) | (h > 169)) & colorful & (s > 122),
        "yellow": (h >= 21) & (h < 36) & (s > 42) & (v > 125),
        "green": (h >= 36) & (h < 86) & colorful,
        "blue": (h >= 86) & (h < 133) & colorful,
        "purple": (h >= 133) & (h <= 169) & colorful,
    }


def held_overlap(settled: np.ndarray, raised: np.ndarray, color: str) -> tuple[float, float]:
    """Appearance co-motion from closed through raised, in the moving wrist's frame."""
    roi = np.s_[55:445, 80:560]
    a, b = (masks_by_color(im[roi])[color] for im in (settled, raised))
    return float((a & b).sum() / max(1, int((a | b).sum()))), float(b.mean())


def patches(rgb: np.ndarray, *, wrist: bool = False) -> list[Patch]:
    """Detect isolated colour components. No object vocabulary or scene identifiers."""
    masks = masks_by_color(rgb)
    found = []
    for color, mask in masks.items():
        # A component's enclosing ellipse gives the rim centre, even with specular gaps.
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            x, y, w, d = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if min(w, d) < 8 or area < 80 or area < 0.42 * w * d or not 0.38 < w / d < 2.6:
                continue
            if not wrist and (max(w, d) > 135 or y < 45 or y + d > 402 or x < 20 or x + w > 620):
                continue
            found.append(Patch(color, round(x + (w - 1) / 2), round(y + (d - 1) / 2), w, d, area))
    return sorted(found, key=lambda p: -p.area)[:18]


def locate(
    grid: tuple[int, int], height: float, candidates: list[Patch]
) -> tuple[np.ndarray, Patch | None]:
    """Snap only nearby proposals. Preserve an edge choice on wide spans."""
    u, v = grid[0] * 0.639, grid[1] * 0.479
    p = min(candidates, key=lambda c: math.dist((c.u, c.v), (u, v)), default=None)
    if p and math.dist((p.u, p.v), (u, v)) <= max(19, p.width * 0.62):
        u, v = p.u, p.v
    else:
        p = None
    return np.array(pixel_to_table_xyz(u, v, TABLE_SURFACE_Z + height)), p


def reticle(depth: float) -> tuple[float, float]:
    # Wrist optical centre relative to link6, and 30 deg inward tilt.
    return 320.0, 240 + FOCAL * math.tan(math.atan2(0.051, depth + 0.0653) - math.pi / 6)


def wrist_residual(uv: tuple[float, float], depth: float, yaw: float) -> np.ndarray:
    u, v = uv
    tangent = (v - 240) / FOCAL
    z = (depth + 0.0653) / (math.cos(math.pi / 6) - tangent * 0.5)
    across = (u - 320) * z / FOCAL
    forward = 0.051 - z * (0.5 + math.cos(math.pi / 6) * tangent)
    t = math.radians(yaw)
    return np.array(
        [math.cos(t) * across - math.sin(t) * forward, math.sin(t) * across + math.cos(t) * forward]
    )


def wrist_view(rgb: np.ndarray, depth: float, width: int) -> Image.Image:
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    x, y = reticle(depth)
    delta = 0.01 * FOCAL / (depth + 0.0653)
    for n in range(-4, 5):
        for a, b in ((x + n * delta, y), (x, y + n * delta)):
            draw.line((a - 4, b, a + 4, b), fill="cyan", width=2)
            draw.line((a, b - 4, a, b + 4), fill="cyan", width=2)
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline="red", width=2)
    return im.resize((width, width * 3 // 4), Image.Resampling.LANCZOS)
