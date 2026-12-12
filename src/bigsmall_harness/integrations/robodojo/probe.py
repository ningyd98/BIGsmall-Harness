"""Deterministic four-segment calibration using sanctioned RGB and robot proprioception."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .camera_geometry import world_xyz_to_pixel

_ARMS = ("left", "right")
_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_SEGMENTS = (("left", 2, 0.05), ("left", 0, 0.05), ("right", 2, 0.05), ("right", 0, -0.05))


def _frame(row: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "left_ee_pose": row[:7].astype(np.float32),
        "left_ee_joint_state": row[7:8].astype(np.float32),
        "right_ee_pose": row[8:15].astype(np.float32),
        "right_ee_joint_state": row[15:].astype(np.float32),
    }


class EEProbe:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.reset()

    def reset(self) -> None:
        self.obs: dict[str, Any] = {}
        self.command: np.ndarray | None = None
        self.sent = 0
        self.segments: list[dict[str, Any]] = []
        self.frames: dict[str, Any] = {}

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.obs = obs

    def _measured(self) -> np.ndarray:
        state = self.obs["state"]
        return np.concatenate(
            [
                np.asarray(state[f"{arm}_{field}"]).reshape(-1)
                for arm in _ARMS
                for field in ("ee_pose", "ee_joint_state")
            ]
        )

    def _snapshot(self, name: str, measured: np.ndarray) -> None:
        directory = self.directory / "ee_probe_frames"
        directory.mkdir(parents=True, exist_ok=True)
        pixels = {
            arm: world_xyz_to_pixel(*measured[i : i + 3])
            for arm, i in zip(_ARMS, (0, 8), strict=True)
        }
        stats = {}
        for camera in _CAMERAS:
            rgb = np.asarray(self.obs["vision"][camera]["color"])
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError("expected three native uint8 RGB channels")
            image = Image.fromarray(rgb)
            image.save(directory / f"{name}_{camera}.png")
            stats[camera] = {
                "rgb_mean": rgb.mean(axis=(0, 1)).tolist(),
                "dynamic_range_1_99": np.percentile(rgb, [1, 99]).tolist(),
            }
            if camera == "cam_head":
                draw = ImageDraw.Draw(image)
                for arm, (x, y) in pixels.items():
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="red")
                    draw.text((x + 5, y), arm, fill="red")
                image.save(directory / f"{name}_projected.png")
        self.frames[name] = {
            "measured_ee": measured.tolist(),
            "projected_uv": pixels,
            "cameras": stats,
        }

    def get_action(self) -> list[dict[str, np.ndarray]]:
        measured = self._measured()
        if self.command is None:
            self.command = measured.copy()
            for i in (3, 11):
                norm = np.linalg.norm(self.command[i : i + 4])
                if not np.isfinite(norm) or norm < 1e-6:
                    raise ValueError("invalid initial EE quaternion")
                self.command[i : i + 4] /= norm
            self.command[[7, 15]] = 1
            self._snapshot("first", measured)
        elif self.sent > len(self.segments):
            result: dict[str, Any] = {
                "segment": self.sent,
                "command": self.command.tolist(),
                "measured": measured.tolist(),
            }
            for arm, i in zip(_ARMS, (0, 8), strict=True):
                result[f"{arm}_error_m"] = float(
                    np.linalg.norm(measured[i : i + 3] - self.command[i : i + 3])
                )
            self.segments.append(result)
            if self.sent in (2, 4):
                self._snapshot("middle" if self.sent == 2 else "last", measured)
            summary = {
                "vlm_calls": 0,
                "segments": self.segments,
                "frames": self.frames,
                "tracking_passed": len(self.segments) == 4
                and all(s[f"{arm}_error_m"] < 0.015 for s in self.segments for arm in _ARMS),
            }
            path = self.directory / "ee_probe_summary.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        if self.sent == len(_SEGMENTS):
            return [_frame(self.command) for _ in range(20)]
        arm, axis, delta = _SEGMENTS[self.sent]
        i = 0 if arm == "left" else 8
        before = self.command.copy()
        self.command[i + axis] += delta
        # Move smoothly over 14 steps, settle for six; each reported end is measured.
        samples = np.minimum(np.arange(1, 21) / 14, 1)
        chunk = before + samples[:, None] * (self.command - before)
        if axis == 0:
            chunk[:, i + 7] = np.interp(np.arange(20), [0, 5, 9, 14], [1, 0, 0, 1])
        self.sent += 1
        return [_frame(row) for row in chunk]

    def finish(self) -> None:
        """The final hold has no additional calibration endpoints."""
