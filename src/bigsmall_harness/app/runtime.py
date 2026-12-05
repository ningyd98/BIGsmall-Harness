"""声明式具身应用，连接任务、驱动、技能、感知及事件记录。"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import TypeAdapter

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
from bigsmall_harness.app.spec import AppSpec
from bigsmall_harness.core.safety import (
    HardwareUnlockToken,
    SafetyLimits,
    StagePromotionValidator,
    get_safety_limits,
)
from bigsmall_harness.drivers import DriverRegistry, EmbodimentDriver, EnvAdapterDriver
from bigsmall_harness.drivers.hardware import BaseHardwareDriver
from bigsmall_harness.icl import make_icl_tools, verify_package
from bigsmall_harness.models import ModelGateway
from bigsmall_harness.perception import (
    EdgeVLMSceneNode,
    PerceptionNode,
    PerceptionPipeline,
    ProprioStateNode,
    SensorBus,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.skills import SkillContext, SkillDAGExecutor, SkillRegistry, SkillStep, skill
from bigsmall_harness.skills.base import SkillImplementation
from bigsmall_harness.tools import SafeCodeSandbox, Toolkit

type JogGripper = Literal["open", "close"]
_DAG = TypeAdapter(tuple[SkillStep, ...])


@skill(name="observe_workspace", description="刷新工作区在线观测")
def _observe(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    return (ActionPayload(action_id=uuid4().hex, kind="observe"),)


@skill(name="hold_position", description="短暂保持当前末端姿态")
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
        self._motion: ActionController | None = None
        self._toolkit = Toolkit()
        self._sandbox = SafeCodeSandbox()
        self.icl: dict[str, Any] | None = None
        if spec.icl_package_dir is not None:
            package = verify_package(spec.icl_package_dir)
            self.icl = {
                "package_id": package.package_id,
                "manifest_sha256": package.manifest_sha256,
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
                        for p in self.spec.models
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

    def _plan(self, record: MissionRecord, control: MissionControl) -> tuple[SkillStep, ...]:
        if record.skill_name is not None:
            return (SkillStep("debug", record.skill_name, record.inputs),)
        for route in self.spec.mission_routes:
            if any(
                keyword and keyword.casefold() in record.instruction.casefold()
                for keyword in route.keywords
            ):
                return route.steps
        for words, name in (
            ("保持|等待|hold", "hold_position"),
            ("观察|扫描|刷新|observe", "observe_workspace"),
        ):
            if name in self.spec.skills and any(
                word in record.instruction.casefold() for word in words.split("|")
            ):
                return (SkillStep("offline", name),)
        if not self.spec.models:
            raise ValueError("没有适用的离线技能，请使用应用声明的任务指令或配置语言模型")
        schedule = self.motion.metrics()["scheduler"]
        if schedule["tokens"] >= schedule["max_tokens"]:
            raise RuntimeError("模型 Token 预算已用尽")
        catalog = [asdict(item) for item in self.skills.list() if item.name in self.spec.skills]
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "仅输出 JSON 数组，每项包含 step_id、skill_name、inputs、depends_on。"
                    "仅可用注册技能。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"instruction": record.instruction, "skills": catalog}, ensure_ascii=False
                ),
            },
        ]
        complete = (
            self.models.complete_edge
            if schedule["cloud_calls"] >= schedule["max_cloud_calls"]
            else self.models.complete
        )
        response = complete(messages)
        self.motion.account_model(
            control,
            tier=response.tier,
            tokens=response.tokens,
            latency_ms=response.latency_ms,
            sent_bytes=len(json.dumps(messages, ensure_ascii=False).encode()),
            received_bytes=len(response.text.encode()),
        )
        steps = _DAG.validate_json(response.text)
        if not steps or len(steps) > 32:
            raise ValueError("模型返回的任务 DAG 步数无效")
        return steps

    def _execute_mission(self, record: MissionRecord, control: MissionControl) -> MissionResult:
        control.checkpoint()
        self.motion.reset_recovery()
        steps = self._plan(record, control)
        if any(step.skill_name not in self.spec.skills for step in steps):
            raise ValueError("任务引用了应用未启用的技能")
        self.motion.record_g4({"steps": [{**asdict(step), "status": "PENDING"} for step in steps]})
        self.events.publish(
            "mission_plan",
            {"steps": [asdict(step) for step in steps], "seed": self.spec.driver.seed},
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
                return self._policies.run(
                    selected,
                    action,
                    source,
                    instruction=record.instruction,
                    motion=self.motion,
                    control=control,
                    requires_hitl=need_hitl,
                    models=self.models,
                )
            return self.motion.dispatch(action, source, control=control, requires_hitl=need_hitl)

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
        obs = self.sensors.latest()
        world = self.motion.world_state
        health = self.driver.health()
        return {
            "app": self.spec.model_dump(mode="json"),
            "driver": self.driver.capabilities().model_dump(mode="json"),
            "health": health.model_dump(mode="json"),
            "stage": health.stage,
            "clock_domain": health.clock_domain,
            "world_state": world.model_dump(mode="json") if world is not None else None,
            "cameras": [
                {
                    "camera_id": cam.camera_id,
                    "width": cam.width,
                    "height": cam.height,
                    "observation_id": obs.observation_id,
                }
                for cam in obs.cameras
            ]
            if obs
            else [],
            "missions": [record.model_dump(mode="json") for record in self.missions.records()],
            "pending_hitl": [request.model_dump(mode="json") for request in self.hitl.pending()],
            "models": self.models.status(),
            "policies": self.policy_status(),
            "icl": self.icl,
            "metrics": self.motion.metrics(),
        }

    def policy_status(self) -> list[dict[str, Any]]:
        return self._policies.status()
