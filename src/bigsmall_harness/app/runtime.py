"""声明式具身应用，连接任务、驱动、技能、感知及事件记录。"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock, RLock
from time import monotonic
from typing import Any, Literal, cast
from uuid import uuid4

from bigsmall_harness.app.control import ActionController
from bigsmall_harness.app.events import EventBus
from bigsmall_harness.app.hitl import HitlGate
from bigsmall_harness.app.mission import (
    MissionControl,
    MissionManager,
    MissionRecord,
    MissionResult,
)
from bigsmall_harness.app.policy_runtime import PolicyRuntime
from bigsmall_harness.app.spec import AppSpec, PlanningMode
from bigsmall_harness.core.safety import (
    HardwareUnlockToken,
    SafetyLimits,
    StagePromotionValidator,
    get_safety_limits,
)
from bigsmall_harness.core.sim_faults import (
    SimulationFaultUpdate,
    SimulationReset,
)
from bigsmall_harness.drivers import DriverRegistry, EmbodimentDriver, EnvAdapterDriver
from bigsmall_harness.drivers.hardware import BaseHardwareDriver
from bigsmall_harness.icl import make_icl_tools, verify_package
from bigsmall_harness.models import ModelGateway, ModelResponse, ModelTier, ModelUnavailableError
from bigsmall_harness.perception import (
    EdgeVLMSceneNode,
    PerceptionNode,
    PerceptionPipeline,
    ProprioStateNode,
    SensorBus,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.skills import (
    SkillContext,
    SkillDAGExecutor,
    SkillRegistry,
    SkillSpec,
    SkillStep,
    skill,
)
from bigsmall_harness.skills.base import SkillImplementation
from bigsmall_harness.tools import SafeCodeSandbox, Toolkit

type JogGripper = Literal["open", "close"]
type PlannerSource = Literal["cloud_llm", "edge_llm", "route_fallback", "direct_skill"]
_PLANNING_MODES = frozenset({"llm_first", "edge_only", "routes_first", "routes_only"})
_SIMULATION_ONLY = "故障注入仅允许在 simulation 阶段使用"


@dataclass(frozen=True)
class MissionPlan:
    steps: tuple[SkillStep, ...]
    planner_source: PlannerSource
    model_name: str | None = None
    reasoning_summary: str = ""
    latency_ms: float = 0.0
    tokens: int = 0
    repair_attempts: int = 0


@skill(
    name="observe_workspace",
    description="刷新工作区在线观测",
    input_schema={"type": "object", "additionalProperties": False},
)
def _observe(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    return (ActionPayload(action_id=uuid4().hex, kind="observe"),)


@skill(
    name="hold_position",
    description="短暂保持当前末端姿态",
    input_schema={"type": "object", "additionalProperties": False},
)
def _hold(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    return (ActionPayload(action_id=uuid4().hex, kind="hold", hold_duration_s=0.1),)


def _load_skills(registry: SkillRegistry, path: Path) -> None:
    name = f"bigsmall_local_skills_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载本地技能文件 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        for item in vars(module).values():
            if callable(item) and getattr(item, "__skill_spec__", None) is not None:
                registry.register(cast(SkillImplementation, item))
    except BaseException:
        sys.modules.pop(name, None)
        raise


class EmbodiedApp:
    def __init__(
        self,
        spec: AppSpec,
        *,
        driver: EmbodimentDriver | None = None,
        skills: SkillRegistry | None = None,
        source_path: Path | None = None,
        safety_limits: SafetyLimits | None = None,
        hardware_unlock: HardwareUnlockToken | None = None,
    ) -> None:
        self.spec = spec
        self.source_path = source_path
        self.drivers = DriverRegistry()
        self._limits = safety_limits or get_safety_limits(spec.safety_profile)
        self._hardware_unlock = hardware_unlock
        self.v14_router_method = "M8_adaptive_router"
        self.v14_safety_shield_enabled = True
        self.v14_router_log: list[dict[str, object]] = []
        self.v14_completed_steps: list[dict[str, object]] = []
        self.v14_api_cost_usd = 0.0
        self.v14_local_autonomy = 0.0
        config = spec.driver
        self.driver = driver or self.drivers.create(
            config.name,
            stage=spec.stage,
            transport=config.transport,
            task_id=config.task_id,
            seed=config.seed,
            safety_limits=self._limits,
            adapter_kwargs=config.kwargs,
        )
        self.skills = skills or SkillRegistry()
        registered = {entry.name for entry in self.skills.list()}
        for name, implementation in (("observe_workspace", _observe), ("hold_position", _hold)):
            if name not in registered:
                self.skills.register(implementation)
        if skills is None:
            self.skills.discover()
        if spec.skill_file is not None:
            _load_skills(self.skills, spec.skill_file)
        for name in spec.skills:
            self.skills.get(name)

        self.events = EventBus(spec.session_root)
        self.sensors = SensorBus()
        self.models = ModelGateway(spec.models, emit=self._emit)
        self._policies = PolicyRuntime(spec.policies, self.driver)
        self._edge_vision: EdgeVLMSceneNode | None = None
        self.hitl = HitlGate(self.events, timeout_s=spec.hitl.timeout_s)
        self.missions = MissionManager(self.events, self._execute_mission)
        self._lock = RLock()
        self._planning_lock = Lock()
        self._planning_mode = spec.planning_mode
        self._motion: ActionController | None = None
        self._simulation_seed = config.seed
        self._fault_history: list[dict[str, Any]] = []
        self._fault_sequence = 0
        self._toolkit = Toolkit()
        self._sandbox = SafeCodeSandbox()
        self.icl: dict[str, Any] | None = None
        self._icl_summary: dict[str, Any] | None = None
        if spec.icl_package_dir is not None:
            package = verify_package(spec.icl_package_dir)
            self.icl = {
                "package_id": package.package_id,
                "manifest_sha256": package.manifest_sha256,
            }
            self._icl_summary = {
                **self.icl,
                "file_count": len(package.files),
                "memory_topics": [title[:100] for title, _ in package.exports.memory[:8]],
            }
            for tool in make_icl_tools(spec.icl_package_dir):
                self._toolkit.add_tool(tool)

    @classmethod
    def from_yaml(cls, path: Path, *, profile: Path | None = None) -> EmbodiedApp:
        return cls(AppSpec.from_yaml(path, profile=profile), source_path=path.resolve())

    @property
    def motion(self) -> ActionController:
        if self._motion is None:
            raise RuntimeError("具身应用尚未启动")
        return self._motion

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.publish(event_type, payload)

    @property
    def planning_mode(self) -> PlanningMode:
        with self._planning_lock:
            return self._planning_mode

    def set_planning_mode(self, mode: PlanningMode) -> PlanningMode:
        if mode not in _PLANNING_MODES:
            raise ValueError("规划模式无效")
        with self._planning_lock:
            if self._planning_mode != mode:
                self._planning_mode = mode
                self.events.publish("planner_mode_changed", {"planning_mode": mode})
            return self._planning_mode

    def start(self) -> None:
        with self._lock:
            if self._motion is not None:
                return
            try:
                self.driver.connect()
                health = self.driver.health()
                if health.stage != self.spec.stage:
                    raise ValueError("驱动实际的发布阶段与应用声明不一致")
                access = StagePromotionValidator.validate(
                    self.spec.stage, health.clock_domain, self._limits, self._hardware_unlock
                )
                if access.real_motion_dispatch_enabled and not isinstance(
                    self.driver, BaseHardwareDriver
                ):
                    raise ValueError("真机驱动缺少统一安全契约")
                if self.spec.stage == "simulation" and not self.driver.capabilities().is_simulated:
                    raise ValueError("simulation 只允许仿真驱动")
                nodes: list[PerceptionNode] = [ProprioStateNode()]
                perception = self.spec.perception
                if perception.edge_scene_profile is not None:
                    profiles = [
                        p
                        for p in self.models.profiles
                        if p.tier == "edge" and p.model == perception.edge_scene_profile
                    ]
                    if not profiles:
                        raise ValueError("感知配置引用了未注册的边缘模型")
                    self._edge_vision = EdgeVLMSceneNode(ModelGateway(profiles, emit=self._emit))
                    nodes.append(self._edge_vision)
                pipeline = PerceptionPipeline(
                    nodes,
                    default_geometric_error_m=perception.geometric_error_bound_m,
                    default_motion_bound_m_s=perception.motion_bound_m_s,
                )
                self._motion = ActionController(
                    self.spec,
                    self.driver,
                    self._limits,
                    pipeline,
                    self.sensors,
                    self.events,
                    self.hitl,
                    hardware_unlock=self._hardware_unlock,
                )
                self.events.publish(
                    "app_started",
                    {
                        "app": self.spec.model_dump(mode="json"),
                        "source_path": str(self.source_path) if self.source_path else None,
                        "icl": self.icl,
                    },
                )
                self.motion.observe()
                self.missions.start()
            except BaseException:
                self._motion = None
                if self._edge_vision is not None:
                    self._edge_vision.close()
                    self._edge_vision = None
                self.driver.disconnect()
                raise

    def stop(self) -> None:
        with self._lock:
            if self._motion is None:
                return
            self.hitl.wake()
            self.missions.stop()
            self.driver.disconnect()
            self._policies.close()
            if self._edge_vision is not None:
                self._edge_vision.close()
                self._edge_vision = None
            self.events.publish("app_stopped", {})
            self._motion = None

    def submit_mission(self, instruction: str, *, preempt: bool = False) -> MissionRecord:
        return self.missions.submit(instruction, preempt=preempt)

    def invoke_skill(self, name: str, inputs: dict[str, Any] | None = None) -> MissionRecord:
        if name not in self.spec.skills:
            raise KeyError(name)
        return self.missions.submit(f"调试技能 {name}", skill_name=name, inputs=inputs)

    def run_once(self, instruction: str, *, timeout_s: float | None = None) -> MissionRecord:
        self.start()
        mission = self.submit_mission(instruction)
        return self.missions.wait(mission.mission_id, timeout_s)

    def require_simulation(self, operation: str) -> None:
        if (
            self.spec.stage == "simulation"
            and self.driver.health().stage == "simulation"
            and self.driver.capabilities().is_simulated
        ):
            return
        self.events.publish(
            "sim_operation_blocked", {"operation": operation, "stage": self.spec.stage}
        )
        raise PermissionError(_SIMULATION_ONLY)

    def _simulation_faults(self, motion: ActionController) -> dict[str, Any]:
        return {**motion.clock.network_settings(), "history": deepcopy(self._fault_history)}

    def simulation_faults(self) -> dict[str, Any]:
        self.require_simulation("read_faults")
        motion = self.motion
        with motion.simulator_operation():
            return self._simulation_faults(motion)

    def apply_simulation_faults(self, payload: object) -> dict[str, Any]:
        self.require_simulation("apply_faults")
        update = SimulationFaultUpdate.from_payload(payload)
        motion = self.motion
        with motion.simulator_operation():
            self.require_simulation("apply_faults")
            if update.fault_type is not None:
                try:
                    result = self.driver.query(
                        "inject_fault",
                        {"fault_type": update.fault_type, "parameters": update.parameters},
                    )
                except KeyError as exc:
                    raise ValueError("当前仿真驱动不支持此故障") from exc
                except RuntimeError as exc:
                    raise RuntimeError("仿真驱动未能注入故障") from exc
                if result.get("applied") is not True:
                    raise RuntimeError("仿真驱动未确认故障已注入")
            motion.clock.configure_network(
                rtt_ms=update.network_rtt_ms,
                loss_rate=update.network_loss_rate,
                pause=update.pause_world_during_thinking,
            )
            self._fault_sequence += 1
            observation = self.sensors.latest()
            entry = {
                **motion.clock.network_settings(),
                "fault_type": update.fault_type,
                "parameters": update.parameters,
                "sequence": self._fault_sequence,
                "timestamp": datetime.now(UTC).isoformat(),
                "sim_time_s": observation.sim_time_s if observation is not None else None,
            }
            self._fault_history.append(entry)
            self.events.publish("fault_injected", entry)
            if update.fault_type in {"CAMERA_NOISE", "CLEAR_CAMERA_NOISE"}:
                motion.observe(phase="sensor_changed")
            return self._simulation_faults(motion)

    def reset_simulation(self, payload: object) -> dict[str, Any]:
        self.require_simulation("reset_scene")
        request = SimulationReset.from_payload(payload)
        motion = self.motion
        with (
            self.missions.manual_operation(operation="重置仿真场景", require_idle_queue=True),
            motion.simulator_operation(),
        ):
            self.require_simulation("reset_scene")
            seed = self._simulation_seed + 1 if request.seed is None else request.seed
            try:
                response = self.driver.query("reset_scene", {"seed": seed})
            except KeyError as exc:
                raise ValueError("当前仿真驱动不支持重置场景") from exc
            except RuntimeError as exc:
                raise RuntimeError("仿真驱动未能重置场景") from exc
            observation = ObservationPayload.model_validate(response.get("observation"))
            self._simulation_seed = seed
            self._fault_history.clear()
            result = {"seed": seed, "frame_seq": motion.reset_scene_observation(observation, seed)}
            self.events.publish("scene_reset", result)
            return result

    def _route(self, instruction: str) -> tuple[SkillStep, ...] | None:
        text = instruction.casefold()
        for route in self.spec.mission_routes:
            if any(keyword and keyword.casefold() in text for keyword in route.keywords):
                return route.steps
        for words, name in (
            ("保持|等待|hold", "hold_position"),
            ("观察|扫描|刷新|observe", "observe_workspace"),
        ):
            if name in self.spec.skills and any(word in text for word in words.split("|")):
                return (SkillStep("offline", name),)
        return None

    def skill_specs(self) -> tuple[SkillSpec, ...]:
        driver_id = self.driver.capabilities().driver_id
        specs = [self.skills.get(name).spec for name in self.spec.skills]
        return tuple(
            replace(spec, input_schema=spec.input_schema_overrides[driver_id])
            if driver_id in spec.input_schema_overrides
            else spec
            for spec in specs
        )

    def _plan(self, record: MissionRecord, control: MissionControl) -> MissionPlan:
        if record.skill_name is not None:
            return MissionPlan(
                (SkillStep("debug", record.skill_name, record.inputs),), "direct_skill"
            )
        route = self._route(record.instruction)
        mode = self.planning_mode
        if route is not None and mode in ("routes_first", "routes_only"):
            return MissionPlan(
                route, "route_fallback", reasoning_summary="使用应用声明的任务路由。"
            )
        if mode == "routes_only":
            raise ValueError("当前为仅规则模式，指令未匹配应用声明的任务路由")

        from bigsmall_harness.app.planner import NaturalLanguageDAGPlanner, PlanValidationError

        edge_configured = any(
            profile.tier == "edge" and profile.provider != "offline"
            for profile in self.models.profiles
        )
        last_tier: ModelTier | None = None
        calls = spent_tokens = 0
        model_ms = 0.0

        def request(
            messages: list[dict[str, Any]], camera_content: dict[str, Any] | None
        ) -> ModelResponse:
            nonlocal last_tier, calls, spent_tokens, model_ms
            control.checkpoint()
            schedule = self.motion.metrics()["scheduler"]
            if schedule["tokens"] >= schedule["max_tokens"]:
                raise ModelUnavailableError("模型 Token 预算已用尽")
            use_edge = (
                mode == "edge_only"
                or schedule["cloud_calls"] >= schedule["max_cloud_calls"]
                or last_tier == "edge"
                or (mode == "llm_first" and last_tier == "cloud" and edge_configured)
            )
            calls += 1
            started = monotonic()
            try:
                response = (
                    self.models.complete_edge(
                        messages, camera_content=camera_content, update_tier=True
                    )
                    if use_edge
                    else self.models.complete(messages, camera_content=camera_content)
                )
            finally:
                model_ms += (monotonic() - started) * 1000
            last_tier = response.tier
            spent_tokens += response.tokens
            control.checkpoint()
            sent_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
            if camera_content is not None and any(
                profile.tier == response.tier
                and profile.model == response.model
                and profile.supports_vision
                for profile in self.models.profiles
            ):
                sent_bytes += len(json.dumps(camera_content).encode())
            self.motion.account_model(
                control,
                tier=response.tier,
                tokens=response.tokens,
                latency_ms=response.latency_ms,
                sent_bytes=sent_bytes,
                received_bytes=len(response.text.encode()),
            )
            control.checkpoint()
            return response

        try:
            if not self.models.profiles:
                raise ModelUnavailableError("应用未配置规划模型")
            observation, world = self.motion.observe(record.mission_id)
            planner = NaturalLanguageDAGPlanner(
                self.skill_specs(), allow_legacy_array=mode == "routes_first"
            )
            attach_camera = self.spec.attach_camera_frame and any(
                profile.supports_vision for profile in self.models.profiles
            )
            plan = planner.plan(
                record.instruction,
                world,
                request,
                icl_summary=self._icl_summary,
                observation=observation if attach_camera else None,
            )
        except (ModelUnavailableError, PlanValidationError) as exc:
            if route is None or not self.spec.allow_route_fallback:
                raise ValueError(
                    f"无法完成模型规划。{exc}。请检查模型连接或使用应用声明的任务指令"
                ) from exc
            repairs = (
                exc.repair_attempts if isinstance(exc, PlanValidationError) else max(0, calls - 1)
            )
            self.events.publish(
                "planner_fallback",
                {
                    "planning_mode": mode,
                    "reason": str(exc),
                    "repair_attempts": repairs,
                    "latency_ms": model_ms,
                    "tokens": spent_tokens,
                },
                mission_id=record.mission_id,
            )
            return MissionPlan(
                route,
                "route_fallback",
                reasoning_summary="模型规划不可用，使用匹配的任务路由。",
                latency_ms=model_ms,
                tokens=spent_tokens,
                repair_attempts=repairs,
            )
        return MissionPlan(
            plan.steps,
            "cloud_llm" if plan.tier == "cloud" else "edge_llm",
            model_name=plan.model_name,
            reasoning_summary=plan.reasoning_summary,
            latency_ms=model_ms,
            tokens=plan.tokens,
            repair_attempts=plan.repair_attempts,
        )

    def _execute_mission(self, record: MissionRecord, control: MissionControl) -> MissionResult:
        control.checkpoint()
        self.motion.reset_recovery()
        plan = self._plan(record, control)
        steps = plan.steps
        if any(step.skill_name not in self.spec.skills for step in steps):
            raise ValueError("任务引用了应用未启用的技能")
        self.motion.record_g4({"steps": [{**asdict(step), "status": "PENDING"} for step in steps]})
        plan_event = asdict(plan)
        plan_event["steps"] = list(plan_event["steps"])
        self.events.publish(
            "mission_plan",
            {**plan_event, "seed": self._simulation_seed},
            mission_id=record.mission_id,
        )

        capabilities = self.driver.capabilities()

        def context() -> SkillContext:
            control.checkpoint()
            obs, world = self.motion.observe(record.mission_id)
            return SkillContext(
                world,
                obs,
                toolkit=self._toolkit,
                sandbox=self._sandbox,
                fast_policy=self._policies.default_handle(),
                driver_name=capabilities.driver_id,
            )

        def dispatch(
            action: ActionPayload, source: ObservationPayload, need_hitl: bool
        ) -> StepFeedback:
            selected = action.params.get("fast_policy")
            if action.kind == "skill" and isinstance(selected, str):
                feedback = self._policies.run(
                    selected,
                    action,
                    source,
                    instruction=record.instruction,
                    motion=self.motion,
                    control=control,
                    requires_hitl=need_hitl,
                    models=self.models,
                )
            else:
                feedback = self.motion.dispatch(
                    action,
                    source,
                    control=control,
                    requires_hitl=need_hitl,
                    skill_step_id=action.step_id.rsplit(":", 1)[0],
                )
            return self.motion.refresh_moving_target(feedback, control)

        def emit(event_type: str, payload: dict[str, Any]) -> None:
            if event_type == "g4_ledger":
                self.motion.record_g4(payload)
            self.events.publish(event_type, payload, mission_id=record.mission_id)

        simulation = self.spec.stage == "simulation" and capabilities.is_simulated
        executor = SkillDAGExecutor(
            self.skills,
            context,
            dispatch,
            emit=emit,
            max_retries=self.spec.middleware.max_local_retries,
            autonomous_skills=self.spec.hitl.autonomous_skills if simulation else (),
            allow_simulated_grasp_recovery=(
                simulation
                and isinstance(self.driver, EnvAdapterDriver)
                and capabilities.driver_id == "bigsmall_franka"
            ),
        )
        results = executor.execute(steps)
        control.checkpoint()
        states = {str(result.metadata.get("step_id")): result.status for result in results}
        self.motion.record_g4(
            {
                "steps": [
                    {**asdict(step), "status": states.get(step.step_id, "BLOCKED")}
                    for step in steps
                ],
                **executor.ledger.summary(),
                "local_recoveries": executor.local_recoveries,
            }
        )
        errors = [
            result.error_message or result.status
            for result in results
            if result.status != "SUCCEEDED"
        ]
        return MissionResult(
            not errors, "；".join(errors), tuple(asdict(result) for result in results)
        )

    def trigger_estop(self, reason: str) -> None:
        self.driver.estop(reason)
        self.missions.estop(reason)
        self.hitl.wake()
        self.events.publish("estop", {"active": True, "reason": reason})

    def reset_estop(self, operator_id: str) -> None:
        if not operator_id.strip():
            raise ValueError("解除急停需要操作者标识")
        self.missions.reset_estop()
        self.driver.reset_estop(operator_id)
        self.events.publish("estop", {"active": False, "operator_id": operator_id})

    def manual_jog(
        self, delta_pose: tuple[float, float, float], gripper: JogGripper | None = None
    ) -> StepFeedback:
        if self.driver.health().estop_active:
            source = self.sensors.latest()
            return StepFeedback(
                accepted=False,
                error_code="ESTOPPED",
                message="急停锁定中",
                sim_time_s=source.sim_time_s if source is not None else 0,
            )
        with self.missions.manual_operation():
            source, _ = self.motion.observe()
            action = ActionPayload(
                action_id=uuid4().hex,
                step_id="manual_jog",
                kind="directional_delta",
                delta_pose=delta_pose,
                expected_duration_s=0.1,
                skill_name={"open": "RELEASE", "close": "GRASP"}.get(gripper or ""),
                params={"gripper": -1.0 if gripper == "open" else 1.0} if gripper else {},
            )
            return self.motion.dispatch(action, source)

    def state(self) -> dict[str, Any]:
        world, cameras, frame_seq = self.motion.observation_snapshot()
        health = self.driver.health()
        return {
            "app": self.spec.model_dump(mode="json"),
            "driver": self.driver.capabilities().model_dump(mode="json"),
            "health": health.model_dump(mode="json"),
            "stage": health.stage,
            "clock_domain": health.clock_domain,
            "world_state": world.model_dump(mode="json") if world is not None else None,
            "cameras": cameras,
            "frame_seq": frame_seq,
            "missions": [record.model_dump(mode="json") for record in self.missions.records()],
            "pending_hitl": [request.model_dump(mode="json") for request in self.hitl.pending()],
            "planning_mode": self.planning_mode,
            "models": self.models.status(),
            "policies": self.policy_status(),
            "icl": self.icl,
            "metrics": self.motion.metrics(),
        }

    def policy_status(self) -> list[dict[str, Any]]:
        return self._policies.status()
