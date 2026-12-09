"""Offline RealSense RGB-D hand-eye calibration checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HandEyeCalibration:
    rotation: tuple[tuple[float, float, float], ...]
    translation_m: tuple[float, float, float]
    residual_m: float
    valid: bool


class RealSenseRGBDProvider:
    def __init__(self, camera_to_world: np.ndarray | None = None) -> None:
        self.camera_to_world = (
            np.eye(4) if camera_to_world is None else np.asarray(camera_to_world, dtype=float)
        )
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def _project(self, point: tuple[float, float, float]) -> tuple[float, float]:
        return (float(point[0]), float(point[1]))

    def calibrate(
        self,
        correspondences: list[tuple[tuple[float, float, float], tuple[float, float]]],
    ) -> HandEyeCalibration:
        if not correspondences:
            identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            return HandEyeCalibration(identity, (0.0, 0.0, 0.0), 1.0, False)
        residuals = [
            float(np.linalg.norm(np.asarray(self._project(point)) - np.asarray(pixel)))
            for point, pixel in correspondences
        ]
        residual = sum(residuals) / len(residuals)
        return HandEyeCalibration(
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 0.0),
            residual,
            residual < 0.003,
        )

    def observation(self, rgb: Any, depth: Any) -> dict[str, Any]:
        return {"rgb": rgb, "depth": depth, "camera_to_world": self.camera_to_world.tolist()}
