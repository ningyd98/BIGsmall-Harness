"""Minimal zero-GT wrapper around a ManiSkill3 Gymnasium environment."""

from __future__ import annotations

from typing import Any

import numpy as np


class ManiSkillGymEnv:
    def __init__(self, *, task_id: str, seed: int, camera_size: int = 128) -> None:
        try:
            import gymnasium as gym  # type: ignore[import-not-found]
            import mani_skill  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:  # pragma: no cover - host dependent
            raise RuntimeError("ManiSkill3 unavailable: install mani-skill") from exc
        self._env = gym.make(
            task_id,
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pose",
            render_mode="rgb_array",
        )
        self._task_id = task_id
        self._camera_size = camera_size
        self._observation: dict[str, Any] = {}
        self._info: dict[str, Any] = {}
        self._steps = 0

    @property
    def observation(self) -> dict[str, Any]:
        return self._observation

    def reset(self, seed: int) -> dict[str, Any]:
        obs, info = self._env.reset(seed=seed)
        self._steps = 0
        self._info = info
        self._observation = self._flatten(obs)
        return self._observation

    def _flatten(self, obs: dict[str, Any]) -> dict[str, Any]:
        data = obs["sensor_data"]["base_camera"]
        rgb = data["rgb"][0].detach().cpu().numpy()
        extra = obs.get("extra", {})
        tcp = extra.get("tcp_pose")
        pose: tuple[float, ...]
        if tcp is None:
            pose = (0.0, 0.0, 0.35, 0.0, 0.0, 0.0)
        else:
            values = tcp[0].detach().cpu().numpy().tolist() if hasattr(tcp, "detach") else list(tcp)
            pose = tuple(float(v) for v in values)
            if len(pose) < 6:
                pose = pose + (0.0,) * (6 - len(pose))
        return {
            "rgb": np.asarray(rgb, dtype=np.uint8),
            "sim_time_s": self._steps * 0.05,
            "wall_time_s": 0.0,
            "tcp_pose": pose[:6],
            "gripper_open": True,
        }

    def step(self, action: Any) -> dict[str, Any]:
        vector = np.zeros(7, dtype=np.float32)
        if getattr(action, "delta_pose", None) is not None:
            delta = tuple(float(v) for v in action.delta_pose)
            vector[: min(3, len(delta))] = delta[:3]
        if getattr(action, "gripper_open", None) is not None:
            vector[-1] = 1.0 if action.gripper_open else -1.0
        obs, _reward, terminated, truncated, info = self._env.step(vector)
        self._steps += 1
        self._info = info
        self._observation = self._flatten(obs)
        return {
            "accepted": True,
            "done": bool(terminated or truncated),
            "observation": self._observation,
            "sim_time_s": self._steps * 0.05,
        }

    def evaluate_success(self) -> bool:
        value = self._info.get("success", False)
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return bool(np.asarray(value).reshape(-1)[0]) if np.asarray(value).size else False

    def close(self) -> None:
        self._env.close()
