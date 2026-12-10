"""Core 9 泛化 MuJoCo 评测适配器（v1.3，单臂 Stage 2 已接入）。"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.dual_arm_suite import DualArmSceneSuite
from bigsmall_harness.envs.generalized_mujoco.observation import (
    build_observation,
    stable_context_hash,
)
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.envs.generalized_mujoco.scene_builder import (
    build_scene,
    scene_instruction,
    scene_task_ids,
)
from bigsmall_harness.envs.generalized_mujoco.single_arm_suite import (
    SingleArmSceneSuite,
    SuiteActionResult,
)
from bigsmall_harness.perception.multi_object_rgbd import MultiObjectPerception
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CapabilitiesSpec,
    ObservationPayload,
    ResourceSpec,
    StepFeedback,
)
from bigsmall_harness.schemas.scene_spec import (
    EVERYDAY_DUAL_SCENE_IDS,
    EVERYDAY_SCENE_IDS,
    OODConfig,
)

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite
    from bigsmall_harness.envs.generalized_mujoco.runtime import WristTelemetryObserver

_SINGLE_SEED_RANGES: dict[str, tuple[int, int]] = {
    "S-A1": (2026128100, 20),
    "S-A2": (2026128120, 20),
    "S-A3": (2026128140, 20),
    "S-B1": (2026128160, 20),
    "S-C1": (2026128180, 20),
    "S-C2": (2026128200, 20),
}
_DUAL_SEED_RANGES: dict[str, tuple[int, int]] = {
    "S-D1": (2026128700, 20),
    "S-D2": (2026128720, 20),
    "S-D3": (2026128740, 20),
}
_EVERYDAY_SEED_RANGES: dict[str, tuple[int, int]] = {
    "S-F1": (2026128800, 15),
    "S-F2": (2026128820, 15),
    "S-F3": (2026128840, 15),
    "S-F1b": (2026128860, 15),
    "S-F2b": (2026128880, 15),
    "S-F3b": (2026128900, 15),
}
_SEED_RANGES = {**_SINGLE_SEED_RANGES, **_DUAL_SEED_RANGES, **_EVERYDAY_SEED_RANGES}
_SCENE_TASK_IDS = scene_task_ids(include_everyday=True)
_LANGUAGE_VARIANTS = (0, 1, 2, 3, 4)


class GeneralizedMujocoAdapter(EnvAdapter):
    def __init__(
        self,
        *,
        ood_mode: str = "none",
        ood_language_variant: int = 0,
        width: int = 384,
        height: int = 288,
        seed: int | None = None,
        platform_speed_m_s: float | None = None,
    ) -> None:
        self._ood = OODConfig(mode=ood_mode, language_variant=ood_language_variant)  # type: ignore[arg-type]
        self._width = width
        self._height = height
        self._seed_override = seed
        self._platform_speed_m_s = platform_speed_m_s
        self._runtime: SceneRuntime | None = None
        self._perception = MultiObjectPerception()
        self._suite: SingleArmSceneSuite | DualArmSceneSuite | EverydayContactSuite | None = None
        self._everyday_suite: EverydayContactSuite | None = None
        self._episode_id = "uninitialized"
        self._task_id = ""
        self._seed = 0
        self._step_index = 0
        self._wall_t0 = time.monotonic()
        self._context_hash = "uninitialized"
        self._scene_generation = 0
        self._instruction = ""
        self._abstained = False
        self._camera_policy = "all"
        self._moka_overlay = True
        self._dynamic_servo = False
        self._safety_shield = True
        self._ft_shield = True
        self._compliance = True

    def _ood_for_seed(self, seed: int) -> OODConfig:
        if "OOD-4" in self._ood.dimensions():
            return self._ood.model_copy(
                update={"language_variant": seed % max(1, len(_LANGUAGE_VARIANTS))}
            )
        return self._ood

    def manifest(self) -> BenchmarkManifestV1:
        tasks: list[BenchmarkTaskSpec] = []
        for scene_id in _SCENE_TASK_IDS:
            base, count = _SEED_RANGES[scene_id]
            seeds = tuple(base + index for index in range(count))
            instructions = {
                str(seed): scene_instruction(scene_id, seed, self._ood_for_seed(seed))
                for seed in seeds
            }
            tasks.append(
                BenchmarkTaskSpec(
                    task_id=scene_id,
                    seeds=seeds,
                    instruction=scene_instruction(scene_id, seeds[0], self._ood_for_seed(seeds[0])),
                    max_steps=70,
                    instructions_by_seed=instructions,
                    native={
                        "scene_family": (
                            "dual_arm"
                            if scene_id in EVERYDAY_DUAL_SCENE_IDS or scene_id in _DUAL_SEED_RANGES
                            else "single_arm"
                        )
                    },
                )
            )
        return BenchmarkManifestV1(
            benchmark="generalized_sim",
            benchmark_version="1.3.0",
            adapter_version="1.3.0",
            transport="subprocess",
            runtime_profile="generalized_mujoco",
            clock_domain="SIM_TIME_V1",
            safety_profile="default",
            resources=ResourceSpec(gpus=0, cpus=2.0, memory_mb=4096, startup_timeout_s=120.0),
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object"},
                observation_channels=(
                    "overhead_rgbd",
                    "wrist_rgb",
                    "left_wrist_rgb",
                    "right_wrist_rgb",
                    "proprio",
                    "wrist_ft",
                ),
                supports_non_pausing_hold=True,
            ),
            tasks=tuple(tasks),
        )

    def configure_for_agent(
        self,
        *,
        camera_policy: str = "all",
        moka_overlay: bool = True,
        dynamic_servo: bool = False,
        safety_shield: bool = True,
        enable_ft_shield: bool = True,
        enable_compliance: bool = True,
    ) -> None:
        self._camera_policy = camera_policy
        self._moka_overlay = moka_overlay
        self._dynamic_servo = dynamic_servo
        self._safety_shield = safety_shield
        self._ft_shield = enable_ft_shield
        self._compliance = enable_compliance

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        if task_id not in _SCENE_TASK_IDS:
            raise KeyError(f"unknown generalized scene {task_id!r}")
        self.close()
        self._task_id = task_id
        self._seed = self._seed_override if self._seed_override is not None else seed
        self._episode_id = episode_id
        self._step_index = 0
        self._scene_generation += 1
        self._wall_t0 = time.monotonic()
        self._abstained = False
        built = build_scene(task_id, self._seed, self._ood_for_seed(self._seed))
        depth_noise = 0.006 if "OOD-3" in built.spec.ood.dimensions() else 0.0
        depth_dropout = 0.12 if "OOD-3" in built.spec.ood.dimensions() else 0.0
        self._runtime = SceneRuntime(
            built,
            width=self._width,
            height=self._height,
            depth_noise_m=depth_noise,
            depth_dropout=depth_dropout,
            platform_speed_m_s=self._platform_speed_m_s,
        )
        self._perception.reset()
        if task_id in EVERYDAY_SCENE_IDS:
            from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite

            self._everyday_suite = EverydayContactSuite(
                self._runtime,
                instruction=built.spec.instruction,
                enable_ft_shield=self._ft_shield,
                enable_compliance=self._compliance,
            )
            self._everyday_suite.observe_callback = self.observe
            self._suite = self._everyday_suite
        elif task_id.startswith("S-D"):
            self._suite = DualArmSceneSuite(
                self._runtime,
                seed=self._seed,
                safety_shield_enabled=self._safety_shield,
            )
            self._suite.observe_callback = self._refresh_online_frame
        else:
            self._suite = SingleArmSceneSuite(
                self._runtime,
                seed=self._seed,
                dynamic_servo_enabled=self._dynamic_servo,
                safety_shield_enabled=self._safety_shield,
            )
            self._suite.observe_callback = self._refresh_online_frame
        self._instruction = built.spec.instruction
        self._context_hash = stable_context_hash(task_id, self._seed, episode_id)
        return self.observe()

    def set_wrist_telemetry_observer(self, observer: WristTelemetryObserver | None) -> None:
        if self._runtime is None:
            raise RuntimeError("episode not started")
        self._runtime.set_wrist_telemetry_observer(observer)

    def _refresh_online_frame(self) -> Any:
        self.observe()
        return self._perception.last_frame

    def observe(self) -> ObservationPayload:
        if self._runtime is None:
            raise RuntimeError("episode not started")
        allowed = ["overhead_rgbd"] if self._camera_policy == "single_view" else None
        observation = build_observation(
            self._runtime,
            self._perception,
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=float(self._runtime.data.time),
            wall_time_s=time.monotonic() - self._wall_t0,
            context_hash=self._context_hash,
            instruction=self._instruction,
            camera_ids=allowed,
        )
        if not self._moka_overlay:
            metadata = dict(observation.metadata)
            metadata.pop("moka_overlay", None)
            metadata.pop("moka_global_ids", None)
            observation = observation.model_copy(update={"metadata": metadata})
        if self._everyday_suite is not None:
            return self._everyday_suite.observe(observation)
        if isinstance(self._suite, (SingleArmSceneSuite, DualArmSceneSuite)):
            self._suite.online_frame = self._perception.last_frame
            if isinstance(self._suite, DualArmSceneSuite):
                self._suite.moka_ids = tuple(
                    int(value) for value in observation.metadata.get("moka_global_ids", [])
                )
                markers = observation.metadata.get("moka_markers", {})
                self._suite.moka_reprojection_px = max(
                    (float(item.get("reprojection_error_px", 0.0)) for item in markers.values()),
                    default=0.0,
                )
        return observation

    def hold(self, duration_s: float) -> StepFeedback:
        if self._runtime is None:
            raise RuntimeError("episode not started")
        before_steps = self._runtime.mj_step_count
        self._runtime.hold(max(0.0, float(duration_s)))
        self._step_index += 1
        observation = self.observe()
        return StepFeedback(
            accepted=True,
            done=False,
            message=f"held {duration_s:.3f}s",
            physics_steps=int(self._runtime.mj_step_count - before_steps),
            sim_time_s=observation.sim_time_s,
            observation=observation,
        )

    def step(self, action: ActionPayload) -> StepFeedback:
        if self._runtime is None or self._suite is None:
            raise RuntimeError("episode not started")
        if action.kind == "hold":
            return self.hold(0.05 if action.hold_duration_s is None else action.hold_duration_s)
        if action.kind == "observe":
            self._runtime.wait(0.1)
            self._step_index += 1
            observation = self.observe()
            return StepFeedback(
                accepted=True,
                sim_time_s=observation.sim_time_s,
                observation=observation,
            )
        self._step_index += 1
        if action.kind in {"stop", "abstain"} or action.abstain:
            self._abstained = True
            if isinstance(self._suite, SingleArmSceneSuite):
                self._suite.abstained = True
            observation = self.observe()
            return StepFeedback(
                accepted=True,
                done=True,
                message="abstained" if (action.kind == "abstain" or action.abstain) else "stopped",
                sim_time_s=observation.sim_time_s,
                observation=observation,
                details={"abstained": True},
            )
        if isinstance(self._suite, (SingleArmSceneSuite, DualArmSceneSuite)):
            self._suite.online_frame = self._perception.last_frame
        before_steps = self._runtime.mj_step_count
        if str(action.skill_name or "").upper() == "REINSTRUCT" and isinstance(
            action.params.get("instruction"), str
        ):
            self._instruction = str(action.params["instruction"])
        try:
            result = self._suite.execute(action)
        except Exception as exc:  # noqa: BLE001
            observation = self.observe()
            return StepFeedback(
                accepted=False,
                error_code=f"EXECUTION_ERROR:{type(exc).__name__}",
                message=str(exc),
                sim_time_s=observation.sim_time_s,
                observation=observation,
                safety_violation=not math.isfinite(float(self._runtime.data.time)),
            )
        if isinstance(result, dict):
            accepted = bool(result.get("accepted", False))
            error_code = result.get("error_code")
            message = str(result.get("message", ""))
            details = dict(result)
            done = bool(result.get("done", False))
        elif isinstance(result, SuiteActionResult):
            accepted = bool(result.accepted)
            error_code = result.error_code
            message = result.message
            details = result.details or {}
            done = result.done
        else:
            accepted = False
            error_code = "UNEXPECTED_SUITE_RESULT"
            message = type(result).__name__
            details = {}
            done = False
        observation = self.observe()
        safety = not bool((self._runtime.data.qpos == self._runtime.data.qpos).all())
        if self._runtime.dual:
            safety = safety or bool(self._runtime.arm_collision_events)
        return StepFeedback(
            accepted=accepted,
            done=done,
            error_code=error_code,
            message=message,
            physics_steps=int(self._runtime.mj_step_count - before_steps),
            sim_time_s=observation.sim_time_s,
            safety_violation=safety,
            observation=observation,
            details=details,
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        if self._suite is None:
            raise RuntimeError("episode not started")
        evaluation = self._suite.evaluate()
        telemetry = self._runtime.telemetry() if self._runtime is not None else {}
        native = {
            **evaluation.native_metrics,
            **telemetry,
            "physics_steps": int(telemetry.get("mj_step_count", 0)),
        }
        return replace(evaluation, native_metrics=native)

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        if name == "workspace_info":
            if self._runtime is None:
                raise RuntimeError("episode not started")
            return {
                "cameras": list(self._runtime.built.cam_names),
                "scene_id": self._task_id,
                "scene_family": self._runtime.built.spec.family,
                "workspace_bounds": {
                    "x": [0.0, 0.85],
                    "y": [-0.6, 0.6],
                    "z": [0.0, 0.7],
                },
            }
        if name == "reset_scene":
            if self._runtime is None:
                raise RuntimeError("episode not started")
            return {
                "observation": self.start_episode(
                    task_id=self._task_id,
                    seed=self._seed,
                    episode_id=self._episode_id,
                ).model_dump(mode="json")
            }
        if name == "inject_fault":
            if self._runtime is None:
                raise RuntimeError("episode not started")
            fault_type = str(params.get("fault_type", ""))
            parameters = params.get("parameters") or {}
            if not isinstance(parameters, dict):
                raise ValueError("故障参数必须是对象")
            if fault_type == "CAMERA_NOISE":
                self._runtime._depth_noise_m = float(parameters.get("depth_noise_m", 0.006))  # noqa: SLF001
                self._runtime._depth_dropout = float(parameters.get("invalid_depth_fraction", 0.12))  # noqa: SLF001
            elif fault_type == "CLEAR_CAMERA_NOISE":
                self._runtime._depth_noise_m = 0.0  # noqa: SLF001
                self._runtime._depth_dropout = 0.0  # noqa: SLF001
            elif fault_type == "OBJECT_SLIP":
                self._runtime._fault_slip = True  # noqa: SLF001
            elif fault_type == "COMPOUND_FAULT":
                self._runtime._compound_fault_pending = True  # noqa: SLF001
            elif self._everyday_suite is not None:
                during_pour = (
                    fault_type.upper() == "CUP_SHIFT" and parameters.get("during_pour") is True
                )
                self._everyday_suite.inject_fault(fault_type, during_pour=during_pour)
                if during_pour:
                    return {"applied": False, "queued": True, "fault_type": fault_type}
            else:
                raise ValueError(f"不支持的泛化场景故障 {fault_type}")
            return {"applied": True, "fault_type": fault_type}
        return super().query(name, params)

    def close(self) -> None:
        if self._runtime is not None:
            try:
                self._runtime.close()
            finally:
                self._runtime = None
                self._suite = None
                self._everyday_suite = None
