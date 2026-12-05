"""具身驱动与既有评测适配器的双向兼容层。"""

from __future__ import annotations

import time
from collections.abc import Callable
from threading import Event, RLock
from typing import Any
from uuid import uuid4

from bigsmall_harness.core.clock import ensure_same_clock_domain
from bigsmall_harness.core.safety import (
    SafetyLimits,
    SimToRealStage,
    StagePromotionValidator,
    get_safety_limits,
)
from bigsmall_harness.drivers.base import DriverHealth, EmbodimentCapabilities, EmbodimentDriver
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.envs.moveit_adapter import MoveItDryRunAdapter
from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.middleware.safety_shield import SafetyShieldMiddleware
from bigsmall_harness.protocols import SubprocessBenchmarkHost
from bigsmall_harness.protocols.transport import BenchmarkClient, InProcessBenchmarkClient
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    ObservationPayload,
    StepFeedback,
)
from bigsmall_harness.schemas.models import BenchmarkTaskSpec, CapabilitiesSpec

type OfflineEvaluator = Callable[[EmbodimentDriver], OfflineEvaluation]
_SIMULATION_QUERIES = frozenset({"inject_fault", "reset_scene"})


class EnvAdapterDriver(EmbodimentDriver):
    """使用既有评测传输接入仿真或只读规划驱动。"""

    def __init__(
        self,
        source: EnvAdapter | BenchmarkClient | SubprocessBenchmarkHost,
        *,
        driver_id: str | None = None,
        stage: SimToRealStage = "simulation",
        task_id: str | None = None,
        seed: int = 0,
        dof: int = 7,
        control_freq_hz: float = 20,
        safety_limits: SafetyLimits | None = None,
    ) -> None:
        StagePromotionValidator.validate(stage, "SIM_TIME_V1", safety_limits or SafetyLimits())
        self._source = (
            InProcessBenchmarkClient(source) if isinstance(source, EnvAdapter) else source
        )
        self._can_plan_dry_run = isinstance(source, MoveItDryRunAdapter)
        self._driver_id = driver_id
        self._stage = stage
        self._default_task = task_id
        self._seed = seed
        self._dof = dof
        self._control_freq_hz = control_freq_hz
        self._client: BenchmarkClient | None = None
        self._manifest: BenchmarkManifestV1 | None = None
        self._latest: ObservationPayload | None = None
        self._task_id = ""
        self._estop = Event()
        self._estop_reason = ""
        self._lock = RLock()
        self._last_heartbeat: float | None = None
        self._limits = safety_limits
        self._shield = SafetyShieldMiddleware(limits=safety_limits)

    def _open(self) -> BenchmarkClient:
        if self._client is None:
            try:
                client = (
                    self._source.start()
                    if isinstance(self._source, SubprocessBenchmarkHost)
                    else self._source
                )
                self._client = client
                self._manifest = client.manifest()
            except BaseException:
                self.disconnect()
                raise
        return self._client

    def benchmark_manifest(self) -> BenchmarkManifestV1:
        with self._lock:
            if self._manifest is None:
                return self._open().manifest()
            return self._manifest

    def capabilities(self) -> EmbodimentCapabilities:
        manifest = self._manifest
        kinds = manifest.capabilities.supported_action_kinds if manifest else ()
        profile = manifest.safety_profile if manifest else "default"
        return EmbodimentCapabilities(
            driver_id=self._driver_id or (manifest.benchmark if manifest else "env_adapter"),
            embodiment_type=f"arm_{self._dof}dof",
            dof=self._dof,
            control_freq_hz=self._control_freq_hz,
            camera_ids=tuple(camera.camera_id for camera in self._latest.cameras)
            if self._latest
            else (),
            supported_action_kinds=kinds,
            supported_stages=("shadow", "dry_run")
            if self._stage == "dry_run"
            else ("simulation", "shadow", "dry_run"),
            default_safety_profile=profile,
        )

    def health(self) -> DriverHealth:
        latest = self._latest
        return DriverHealth(
            connected=latest is not None,
            stage=self._stage,
            clock_domain=latest.clock_domain if latest is not None else "SIM_TIME_V1",
            estop_active=self._estop.is_set() or (latest is not None and latest.estop_engaged),
            watchdog_ok=latest is not None,
            last_heartbeat_s=self._last_heartbeat,
            details={
                "hardware_execution_gate": "LOCKED",
                "sent_to_hardware": False,
                "direct_moveit_execute_called": False,
                "estop_reason": self._estop_reason,
            },
        )

    def connect(self) -> None:
        with self._lock:
            if self._latest is None:
                manifest = self.benchmark_manifest()
                self.start_benchmark_episode(
                    task_id=self._default_task or manifest.tasks[0].task_id,
                    seed=self._seed,
                    episode_id=uuid4().hex,
                )

    def start_benchmark_episode(
        self, *, task_id: str, seed: int, episode_id: str
    ) -> ObservationPayload:
        with self._lock:
            try:
                client = self._open()
                if self._limits is None:
                    self._shield = SafetyShieldMiddleware(
                        limits=get_safety_limits(client.manifest().safety_profile)
                    )
                self._task_id = task_id
                obs = client.start_episode(task_id=task_id, seed=seed, episode_id=episode_id)
                ensure_same_clock_domain(client.manifest().clock_domain, obs.clock_domain)
                return self._record(obs)
            except BaseException:
                self.disconnect()
                raise

    def disconnect(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
            self._latest = None
            self._last_heartbeat = None
            try:
                if client is not None:
                    client.close()
            finally:
                if isinstance(self._source, SubprocessBenchmarkHost):
                    self._source.close()

    def _require_connection(self) -> tuple[BenchmarkClient, ObservationPayload]:
        if self._client is None or self._latest is None:
            raise RuntimeError("驱动尚未连接")
        return self._client, self._latest

    def _record(self, observation: ObservationPayload) -> ObservationPayload:
        self._latest = observation
        self._last_heartbeat = time.monotonic()
        if self._estop.is_set():
            return observation.model_copy(update={"estop_engaged": True})
        return observation

    def read_observation(self) -> ObservationPayload:
        with self._lock:
            client, latest = self._require_connection()
            obs = client.observe(latest.episode_id)
            ensure_same_clock_domain(latest.clock_domain, obs.clock_domain)
            return self._record(obs)

    def send_command(self, action: ActionPayload) -> StepFeedback:
        with self._lock:
            client, latest = self._require_connection()
            obs = (
                latest.model_copy(update={"estop_engaged": True})
                if self._estop.is_set()
                else latest
            )
            decision = self._shield.before_action(
                ActionContext(obs.episode_id, self._task_id, obs, action)
            )
            if decision.outcome != "ALLOW" or self._estop.is_set():
                reason = decision.reasons[0] if decision.reasons else "EMERGENCY_STOP_ENGAGED"
                return StepFeedback(
                    accepted=False,
                    error_code=reason,
                    message=reason,
                    sim_time_s=obs.sim_time_s,
                    observation=obs,
                )
            dry_run = self._stage == "dry_run"
            native_observe = (
                self._stage == "simulation"
                and self._manifest is not None
                and self._manifest.benchmark == "bigsmall_franka"
            )
            if (
                self._stage == "shadow"
                or (action.kind == "observe" and not native_observe)
                or (dry_run and (not self._can_plan_dry_run or action.kind == "hold"))
            ):
                return StepFeedback(
                    accepted=True,
                    sim_time_s=obs.sim_time_s,
                    details={
                        "shadow_only": self._stage == "shadow",
                        "dry_run": dry_run,
                        "sent_to_hardware": False,
                    },
                    observation=self.read_observation(),
                )
            feedback = (
                client.hold(obs.episode_id, action.hold_duration_s or 0)
                if action.kind == "hold"
                else client.step(obs.episode_id, action)
            )
            if feedback.observation is not None:
                ensure_same_clock_domain(obs.clock_domain, feedback.observation.clock_domain)
                self._record(feedback.observation)
            return feedback

    def hold(self, duration_s: float) -> StepFeedback:
        return self.send_command(
            ActionPayload(action_id=uuid4().hex, kind="hold", hold_duration_s=duration_s)
        )

    def estop(self, reason: str) -> None:
        self._estop_reason = reason
        self._estop.set()

    def reset_estop(self, operator_id: str) -> None:
        if not operator_id.strip():
            raise ValueError("解除急停需要操作者标识")
        self._estop_reason = ""
        self._estop.clear()

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if name in _SIMULATION_QUERIES and self._stage != "simulation":
                raise PermissionError("仿真操作仅允许在 simulation 阶段使用")
            client, obs = self._require_connection()
            result = client.query(obs.episode_id, name, params)
            if name == "reset_scene":
                initial = ObservationPayload.model_validate(result.get("observation"))
                if initial.episode_id != obs.episode_id:
                    raise ValueError("场景重置返回了不匹配的回合标识")
                ensure_same_clock_domain(obs.clock_domain, initial.clock_domain)
                result["observation"] = self._record(initial).model_dump(mode="json")
            return result

    def _finish_benchmark_episode(self) -> OfflineEvaluation:
        with self._lock:
            client, obs = self._require_connection()
            self._latest = None
            try:
                return client.stop_episode(obs.episode_id)
            finally:
                self.disconnect()


class DriverBenchmarkAdapter(EnvAdapter):
    """允许任意标准驱动复用评测运行器及独立离线判定。"""

    def __init__(
        self,
        driver: EmbodimentDriver,
        evaluator: OfflineEvaluator | None = None,
        *,
        benchmark_manifest: BenchmarkManifestV1 | None = None,
    ) -> None:
        self._driver = driver
        self._evaluator = evaluator
        self._manifest = benchmark_manifest
        self._episode_id: str | None = None
        self._task_id = ""
        self._shield = SafetyShieldMiddleware()
        self._verdict: OfflineEvaluation | None = None

    def manifest(self) -> BenchmarkManifestV1:
        if self._manifest is not None:
            return self._manifest
        if isinstance(self._driver, EnvAdapterDriver):
            return self._driver.benchmark_manifest()
        caps = self._driver.capabilities()
        return BenchmarkManifestV1(
            benchmark=caps.driver_id,
            benchmark_version="1.0.0",
            adapter_version="1.0.0",
            transport="inprocess",
            clock_domain=self._driver.health().clock_domain,
            safety_profile=caps.default_safety_profile,
            capabilities=CapabilitiesSpec(supported_action_kinds=caps.supported_action_kinds),
            tasks=(
                BenchmarkTaskSpec(
                    task_id="default", seeds=(0,), instruction="驱动连接检查", max_steps=20
                ),
            ),
        )

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        self._episode_id = None
        self._verdict = None
        obs = self._driver.start_benchmark_episode(
            task_id=task_id, seed=seed, episode_id=episode_id
        )
        caps = self._driver.capabilities()
        self._shield = SafetyShieldMiddleware(limits=get_safety_limits(caps.default_safety_profile))
        self._task_id = task_id
        self._episode_id = episode_id
        return obs

    def observe(self) -> ObservationPayload:
        obs = self._driver.read_observation()
        return obs.model_copy(update={"episode_id": self._episode_id or obs.episode_id})

    def _feedback(self, feedback: StepFeedback) -> StepFeedback:
        if feedback.observation is None or self._episode_id is None:
            return feedback
        observation = feedback.observation.model_copy(update={"episode_id": self._episode_id})
        return feedback.model_copy(update={"observation": observation})

    def step(self, action: ActionPayload) -> StepFeedback:
        if self._episode_id is None:
            raise RuntimeError("评测回合尚未启动或已结束")
        obs = self.observe()
        health = self._driver.health()
        if health.estop_active and not obs.estop_engaged:
            obs = obs.model_copy(update={"estop_engaged": True})
        decision = self._shield.before_action(
            ActionContext(obs.episode_id, self._task_id, obs, action)
        )
        if decision.outcome != "ALLOW":
            return StepFeedback(
                accepted=False,
                error_code=decision.reasons[0],
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        if (
            health.stage == "dry_run"
            and isinstance(self._driver, EnvAdapterDriver)
            and self._driver._can_plan_dry_run
            and action.kind not in ("observe", "hold", "stop")
        ):
            return self._feedback(self._driver.send_command(action))
        if health.stage in ("dry_run", "shadow") or action.kind == "observe":
            return StepFeedback(
                accepted=True,
                sim_time_s=obs.sim_time_s,
                observation=obs,
                details={"shadow_only": health.stage == "shadow", "sent_to_hardware": False},
            )
        if health.stage != "simulation" or not self._driver.capabilities().is_simulated:
            return StepFeedback(
                accepted=False,
                error_code="HARDWARE_LOCKED",
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        if action.kind == "hold":
            return self._feedback(self._driver.hold(action.hold_duration_s or 0))
        return self._feedback(self._driver.send_command(action))

    def hold(self, duration_s: float) -> StepFeedback:
        return self.step(
            ActionPayload(action_id=uuid4().hex, kind="hold", hold_duration_s=duration_s)
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        if self._verdict is not None:
            return self._verdict
        if self._episode_id is None:
            raise RuntimeError("评测回合尚未启动或已结束")
        self._episode_id = None
        try:
            if self._evaluator is not None:
                self._verdict = self._evaluator(self._driver)
            elif isinstance(self._driver, EnvAdapterDriver):
                self._verdict = self._driver._finish_benchmark_episode()
            else:
                self._verdict = OfflineEvaluation(False, 0.0, failure_reason="NO_EVALUATOR")
            return self._verdict
        finally:
            self.close()

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._driver.query(name, params)

    def close(self) -> None:
        self._episode_id = None
        self._driver.disconnect()
