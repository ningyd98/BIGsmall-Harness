"""ManiSkill3 protocol adapter (online observations only)."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

import numpy as np

from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CameraFramePayload,
    CapabilitiesSpec,
    ObservationPayload,
    ResourceSpec,
    StepFeedback,
)

_TASKS = ("PickCube-v1", "PushCube-v1", "StackCube-v1")


class ManiSkillBenchmarkAdapter(EnvAdapter):
    """Protocol adapter; no privilege state is exposed through online methods."""

    def __init__(
        self,
        *,
        env_factory: Callable[..., Any] | None = None,
        camera_size: int = 128,
    ) -> None:
        self._factory = env_factory
        self._camera_size = camera_size
        self._env: Any = None
        self._observation: ObservationPayload | None = None
        self._episode_id = "uninitialized"
        self._task_id = _TASKS[0]
        self._step_index = 0

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("mani_skill") is not None

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="maniskill3",
            benchmark_version="3.0.0-protocol",
            adapter_version="1.4.0",
            transport="subprocess",
            runtime_profile="maniskill3",
            clock_domain="SIM_TIME_V1",
            safety_profile="maniskill",
            resources=ResourceSpec(gpus=1, cpus=2.0, memory_mb=8192, startup_timeout_s=120.0),
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object", "properties": {"kind": {"type": "string"}}},
                observation_channels=("base_rgb", "wrist_rgb", "proprio"),
            ),
            tasks=tuple(
                BenchmarkTaskSpec(
                    task_id=task,
                    seeds=(0, 1, 2),
                    instruction=f"ManiSkill3 {task}",
                    max_steps=200,
                    native={"task": task},
                )
                for task in _TASKS
            ),
        )

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError(
                "ManiSkill3 runtime unavailable; install mani-skill in an isolated profile"
            )
        return self._env

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        if self._factory is None and not self.available():
            raise RuntimeError("ManiSkill3 unavailable: mani_skill is not installed")
        if self._factory is None:
            raise RuntimeError("ManiSkill3 env_factory is required for this host")
        self._task_id = task_id
        self._episode_id = episode_id
        self._step_index = 0
        self._env = self._factory(task_id=task_id, seed=seed, camera_size=self._camera_size)
        self._env.reset(seed=seed)
        self._observation = self._make_observation(self._env.observation)
        return self._observation

    def _make_observation(self, raw: dict[str, Any]) -> ObservationPayload:
        rgb = np.asarray(
            raw.get("rgb", np.zeros((self._camera_size, self._camera_size, 3))), dtype=np.uint8
        )
        from io import BytesIO

        from PIL import Image

        image = Image.fromarray(rgb, mode="RGB")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        import base64

        camera = CameraFramePayload(
            camera_id="base_rgb",
            width=image.width,
            height=image.height,
            intrinsics=(200.0, 200.0, image.width / 2.0, image.height / 2.0),
            camera_to_world=tuple(np.eye(4).reshape(-1).tolist()),
            rgb_png_base64=base64.b64encode(buffer.getvalue()).decode("ascii"),
        )
        tcp = tuple(float(v) for v in raw.get("tcp_pose", (0.0,) * 6))
        if len(tcp) != 6:
            tcp = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index}",
            episode_id=self._episode_id or "uninitialized",
            step_index=self._step_index,
            sim_time_s=float(raw.get("sim_time_s", 0.0)),
            wall_time_s=float(raw.get("wall_time_s", 0.0)),
            context_hash=f"maniskill-{self._task_id}-{self._step_index}",
            tcp_pose=(tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5]),
            gripper_open=bool(raw.get("gripper_open", True)),
            cameras=(camera,),
            metadata={"available_cameras": ["base_rgb"], "online_entities": {}},
        )

    def observe(self) -> ObservationPayload:
        env = self._require_env()
        self._observation = self._make_observation(env.observation)
        return self._observation

    def step(self, action: ActionPayload) -> StepFeedback:
        env = self._require_env()
        result = env.step(action)
        self._step_index += 1
        if result.get("observation") is not None:
            self._observation = self._make_observation(result["observation"])
        else:
            self._observation = self.observe()
        return StepFeedback(
            accepted=bool(result.get("accepted", True)),
            done=bool(result.get("done", False)),
            error_code=result.get("error_code"),
            sim_time_s=float(result.get("sim_time_s", self._observation.sim_time_s)),
            observation=self._observation,
        )

    def hold(self, duration_s: float) -> StepFeedback:
        self._require_env()
        return self.step(ActionPayload(action_id="hold", kind="hold", hold_duration_s=duration_s))

    def evaluate_offline(self) -> OfflineEvaluation:
        env = self._require_env()
        success = bool(env.evaluate_success())
        return OfflineEvaluation(
            physical_success=success,
            score=1.0 if success else 0.0,
            failure_reason=None if success else "MANISKILL_TASK_FAILED",
            native_metrics={"protocol": "maniskill3"},
        )

    def close(self) -> None:
        if self._env is not None:
            close = getattr(self._env, "close", None)
            if callable(close):
                close()
            self._env = None
