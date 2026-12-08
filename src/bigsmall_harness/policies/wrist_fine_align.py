"""Bounded wrist-camera fine alignment for near-field bimanual placement."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FineOffset:
    dx_m: float
    dy_m: float
    confidence: float
    clamped: bool


class WristFineAlignController:
    """Map normalized wrist-image residuals to bounded TCP corrections."""

    def __init__(self, *, max_step_m: float = 0.025, min_confidence: float = 0.25) -> None:
        self.max_step_m = max(0.0, max_step_m)
        self.min_confidence = max(0.0, min(1.0, min_confidence))

    def from_pixels(
        self,
        *,
        target_uv: tuple[float, float],
        observed_uv: tuple[float, float],
        image_size: tuple[int, int],
        confidence: float,
        fov_deg: float = 60.0,
    ) -> FineOffset:
        width, height = image_size
        if width <= 0 or height <= 0:
            return FineOffset(0.0, 0.0, 0.0, True)
        dx_px = float(observed_uv[0] - target_uv[0])
        dy_px = float(observed_uv[1] - target_uv[1])
        # Small-angle pinhole approximation; bounded to avoid unstable jumps.
        span_m = 2.0 * 0.45 * 0.5
        dx = dx_px / float(width) * span_m
        dy = dy_px / float(height) * span_m
        scale = min(1.0, self.max_step_m / max(abs(dx), abs(dy), 1e-9))
        clamped = scale < 1.0
        if confidence < self.min_confidence:
            return FineOffset(0.0, 0.0, max(0.0, confidence), True)
        return FineOffset(dx * scale, dy * scale, min(1.0, confidence), clamped)

    def from_world_residual(
        self,
        *,
        target_xyz: tuple[float, float, float],
        tcp_xyz: tuple[float, float, float],
        confidence: float = 1.0,
    ) -> FineOffset:
        dx = float(target_xyz[0] - tcp_xyz[0])
        dy = float(target_xyz[1] - tcp_xyz[1])
        scale = min(1.0, self.max_step_m / max(abs(dx), abs(dy), 1e-9))
        return FineOffset(dx * scale, dy * scale, confidence, scale < 1.0)
