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
        self._gripper_open = True

    @property
    def observation(self) -> dict[str, Any]:
        return self._observation

    def reset(self, seed: int) -> dict[str, Any]:
        obs, info = self._env.reset(seed=seed)
        self._steps = 0
        self._info = info
        self._gripper_open = True
        self._observation = self._flatten(obs)
        return self._observation

    def _flatten(self, obs: dict[str, Any]) -> dict[str, Any]:
        data = obs["sensor_data"]["base_camera"]
        rgb = data["rgb"][0].detach().cpu().numpy()
        depth_raw = data.get("depth")
        depth_m: np.ndarray | None = None
        if depth_raw is not None:
            d_arr = depth_raw[0].detach().cpu().numpy().squeeze(-1).astype(np.float32)
            # ManiSkill3 int16 depth is in millimeters; convert to meters
            depth_m = d_arr / 1000.0

        param = obs.get("sensor_param", {}).get("base_camera", {})
        intrinsics: tuple[float, float, float, float] | None = None
        camera_to_world: tuple[float, ...] | None = None
        if "intrinsic_cv" in param:
            k_mat = param["intrinsic_cv"][0].detach().cpu().numpy()
            intrinsics = (
                float(k_mat[0, 0]),
                float(k_mat[1, 1]),
                float(k_mat[0, 2]),
                float(k_mat[1, 2]),
            )
        if "extrinsic_cv" in param:
            ext = param["extrinsic_cv"][0].detach().cpu().numpy()
            t_wc = np.eye(4, dtype=np.float64)
            t_wc[:3, :4] = ext
            t_cw = np.linalg.inv(t_wc)
            camera_to_world = tuple(float(v) for v in t_cw.reshape(-1).tolist())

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

        goal_xyz: list[float] | None = None
        goal_raw = extra.get("goal_pos")
        if goal_raw is not None:
            g_vals = (
                goal_raw[0].detach().cpu().numpy().tolist()
                if hasattr(goal_raw, "detach")
                else list(goal_raw)
            )
            if len(g_vals) >= 3:
                goal_xyz = [float(g_vals[0]), float(g_vals[1]), float(g_vals[2])]

        return {
            "rgb": np.asarray(rgb, dtype=np.uint8),
            "depth_m": depth_m,
            "intrinsics": intrinsics,
            "camera_to_world": camera_to_world,
            "task_goal_xyz_m": goal_xyz,
            "sim_time_s": self._steps * 0.05,
            "wall_time_s": 0.0,
            "tcp_pose": pose[:6],
            "gripper_open": self._gripper_open,
        }

    def step(self, action: Any) -> dict[str, Any]:
        vector = np.zeros(7, dtype=np.float32)
        if getattr(action, "delta_pose", None) is not None:
            delta = tuple(float(v) for v in action.delta_pose)
            vector[: min(3, len(delta))] = np.clip(delta[:3], -1.0, 1.0)
        params = getattr(action, "params", None) or {}
        if "gripper_open" in params:
            self._gripper_open = bool(params["gripper_open"])
            vector[-1] = 1.0 if self._gripper_open else -1.0
        elif getattr(action, "gripper_open", None) is not None:
            self._gripper_open = bool(action.gripper_open)
            vector[-1] = 1.0 if self._gripper_open else -1.0
        else:
            vector[-1] = 1.0 if self._gripper_open else -1.0
        obs, _reward, terminated, truncated, info = self._env.step(vector)
        self._steps += 1
        self._info = info
        self._observation = self._flatten(obs)
        done = bool(terminated or truncated or self.evaluate_success())
        return {
            "accepted": True,
            "done": done,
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
