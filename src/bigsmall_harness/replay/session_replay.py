"""检查应用会话事件，并用本地仿真重新执行已记录的任务。"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from bigsmall_harness.app.events import StudioEvent, read_session_events
from bigsmall_harness.app.hitl import HitlDecision, HitlRequest
from bigsmall_harness.app.mission import MissionControl, MissionRecord
from bigsmall_harness.app.runtime import EmbodiedApp, MissionPlan
from bigsmall_harness.app.spec import AppSpec, DriverSpec
from bigsmall_harness.devtools.env_manager import default_repo_root
from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillRegistry, SkillStep

_FINISHED = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "ESTOPPED"})
_FAKE_DRIVERS = frozenset({"fake_arm", "fake_manipulation"})
_PROJECTABLE_DRIVERS = _FAKE_DRIVERS | {
    "bigsmall_franka",
    "bigsmall_mujoco",
    "franka_fci",
    "isaac_franka",
    "lerobot_so100",
    "libero",
    "mujoco_franka",
    "piper_can",
    "ros2_moveit",
    "ros2_moveit_dry_run",
    "ur_rtde",
}
_FAKE_FLAGS = frozenset({"render_camera", "tabletop_workstation", "slip_on_first_grasp"})
_FAKE_DISTURBANCES = frozenset(
    {"shift_once_before_grasp_m", "slip_on_first_grasp", "target_drift_m_s"}
)
_DAG = TypeAdapter(tuple[SkillStep, ...])
_TRANSIENT_ACTION_FIELDS = {"action_id", "source_observation_id", "source_context_hash"}


def _read_session(session_dir: Path) -> tuple[StudioEvent, ...]:
    path = session_dir / "events.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"会话目录中需要一个普通 events.jsonl 文件：{session_dir}")
    events = read_session_events(path)
    if not events:
        raise ValueError(f"会话事件为空：{path}")
    session_id = events[0].session_id
    if not session_id or any(
        event.session_id != session_id or event.sequence != index
        for index, event in enumerate(events, start=1)
    ):
        raise ValueError("events.jsonl 的会话标识或事件序号不一致")
    return events


def _is_g3_block(event: StudioEvent) -> bool:
    return event.type == "action_blocked" and event.payload.get("middleware") == "consistency_gate"


def _is_safety_block(event: StudioEvent) -> bool:
    return event.type == "safety_blocked" or (
        event.type == "action_feedback" and event.payload.get("safety_violation") is True
    )


def _is_failure(event: StudioEvent) -> bool:
    if _is_g3_block(event) or _is_safety_block(event):
        return True
    if event.type == "action_feedback":
        return event.payload.get("accepted") is False
    if event.type == "mission_status":
        return event.payload.get("status") in ("FAILED", "ESTOPPED")
    if event.type == "hitl_resolved":
        return event.payload.get("decision") == "reject"
    return event.type in {
        "action_blocked",
        "g4_recovery",
        "hitl_timeout",
        "replay_hitl_blocked",
    } or (event.type == "estop" and event.payload.get("active") is True)


def inspect_session(session_dir: Path) -> dict[str, Any]:
    """按事件序号返回完整时间轴、任务摘要及首次拦截位置。"""
    session_dir = session_dir.resolve()
    events = _read_session(session_dir)
    timeline = [event.model_dump(mode="json") for event in events]
    missions = {
        event.mission_id: event.payload
        for event in events
        if event.type == "mission_status" and event.mission_id is not None
    }
    return {
        "session_id": events[0].session_id,
        "session_dir": str(session_dir),
        "event_count": len(events),
        "event_counts": dict(Counter(event.type for event in events)),
        "timeline": timeline,
        "missions": list(missions.values()),
        "first_failure": next(
            (row for event, row in zip(events, timeline, strict=True) if _is_failure(event)), None
        ),
        "first_g3_block": next(
            (row for event, row in zip(events, timeline, strict=True) if _is_g3_block(event)), None
        ),
        "first_safety_block": next(
            (row for event, row in zip(events, timeline, strict=True) if _is_safety_block(event)),
            None,
        ),
    }


def _trusted_config(
    logged: AppSpec, app_spec: AppSpec | None, app_path: Path | None
) -> tuple[AppSpec, Path | None]:
    if app_path is not None:
        path = app_path.resolve()
        return AppSpec.from_yaml(path), path
    if app_spec is not None:
        return app_spec, None

    # 日志只用来确认是否为固定样板，读取的配置和代码路径均由仓库确定。
    sample = default_repo_root() / "apps/tabletop_arm_workstation"
    sample_skill = sample / "skills.py"
    sample_icl = sample / "icl_package"
    if logged.skill_file is None and logged.icl_package_dir is None:
        return AppSpec(), None
    if (
        logged.skill_file not in (None, sample_skill)
        or logged.icl_package_dir not in (None, sample_icl)
        or any(path.resolve() != path for path in (sample, sample_skill, sample_icl))
    ):
        raise ValueError("会话引用外部技能或知识包，请通过 --app 显式指定受信任的应用配置")
    path = sample / "app.yaml"
    if path.resolve() != path:
        raise ValueError("工作站样板配置路径无效")
    spec = AppSpec.from_yaml(path)
    return spec.model_copy(
        update={
            "skill_file": sample_skill if logged.skill_file is not None else None,
            "icl_package_dir": sample_icl if logged.icl_package_dir is not None else None,
        }
    ), path


def _safe_spec(logged: AppSpec, trusted: AppSpec, output_root: Path) -> AppSpec:
    if logged.driver.name not in _PROJECTABLE_DRIVERS:
        raise ValueError(f"来源驱动不在仿真复现白名单内：{logged.driver.name}")
    source_is_fake = logged.driver.name in _FAKE_DRIVERS
    fake_options = (
        logged.driver.kwargs
        if source_is_fake
        else (trusted.driver.kwargs if trusted.driver.name in _FAKE_DRIVERS else {})
    )
    validated_options = {}
    for name, value in fake_options.items():
        if name in _FAKE_FLAGS and isinstance(value, bool):
            validated_options[name] = value
        elif (
            name in _FAKE_DISTURBANCES - _FAKE_FLAGS
            and type(value) in (int, float)
            and math.isfinite(value)
        ):
            validated_options[name] = value
        else:
            raise ValueError(f"无效的 fake_arm 仿真选项：{name}")
    return logged.model_copy(
        update={
            "driver": DriverSpec(
                name="fake_arm",
                transport="inprocess",
                task_id=logged.driver.task_id,
                seed=logged.driver.seed,
                kwargs=validated_options,
            ),
            "stage": "simulation",
            "session_root": output_root,
            "skill_file": trusted.skill_file,
            "icl_package_dir": trusted.icl_package_dir,
            "models": (),
            "planning_mode": "routes_only",
            "policies": (),
            "perception": logged.perception.model_copy(update={"edge_scene_profile": None}),
            "hitl": logged.hitl.model_copy(
                update={
                    "require_all_actions": (
                        logged.hitl.require_all_actions
                        or trusted.hitl.require_all_actions
                        or logged.stage == "supervised"
                    ),
                }
            ),
            "safety_profile": logged.safety_profile if source_is_fake else trusted.safety_profile,
        }
    )


@dataclass
class _Approval:
    request: HitlRequest
    decision: HitlDecision | None = None


@dataclass
class _Mission:
    record: MissionRecord
    plan: tuple[SkillStep, ...] | None
    approvals: deque[_Approval]
    scene_generation: int
    seed: int


def _read_missions(events: tuple[StudioEvent, ...], seed: int) -> list[_Mission]:
    records: dict[str, MissionRecord] = {}
    ordered: dict[str, tuple[int, int]] = {}
    plans: dict[str, tuple[SkillStep, ...]] = {}
    approvals: dict[str, _Approval] = {}
    by_mission: dict[str, deque[_Approval]] = defaultdict(deque)
    scene_generation = 0
    for event in events:
        mission_id = event.mission_id
        if event.type == "fault_injected":
            raise ValueError("会话含在线故障或网络设置变更，请使用只读回放查看原始证据")
        if event.type == "scene_reset":
            updated_seed = event.payload.get("seed")
            if mission_id is not None or type(updated_seed) is not int or updated_seed < 0:
                raise ValueError("会话中的场景重置种子无效")
            scene_generation += 1
            seed = updated_seed
            continue
        if mission_id is None:
            if event.type in {"mission_status", "mission_plan", "hitl_requested", "hitl_resolved"}:
                raise ValueError("任务事件缺少任务标识")
            continue
        if event.type == "mission_status":
            record = MissionRecord.model_validate(event.payload)
            previous = records.get(mission_id)
            if record.mission_id != mission_id or (
                previous is not None
                and (record.instruction, record.skill_name, record.inputs)
                != (previous.instruction, previous.skill_name, previous.inputs)
            ):
                raise ValueError("会话中的任务标识或指令不一致")
            records[mission_id] = record
            if record.status == "RUNNING":
                ordered.setdefault(mission_id, (scene_generation, seed))
        elif event.type == "mission_plan":
            if (
                mission_id not in ordered
                or mission_id in plans
                or ordered[mission_id] != (scene_generation, event.payload.get("seed"))
            ):
                raise ValueError("会话中的任务计划或种子不一致")
            plans[mission_id] = _DAG.validate_python(event.payload.get("steps"))
        elif event.type == "hitl_requested":
            request = HitlRequest.model_validate(event.payload)
            if (
                request.mission_id != mission_id
                or mission_id not in ordered
                or request.request_id in approvals
            ):
                raise ValueError("会话中的人工审批请求不一致")
            approval = approvals[request.request_id] = _Approval(request)
            by_mission[mission_id].append(approval)
        elif event.type == "hitl_resolved":
            request_id = event.payload.get("request_id")
            approval_to_resolve = approvals.get(request_id) if isinstance(request_id, str) else None
            if (
                approval_to_resolve is None
                or approval_to_resolve.decision is not None
                or approval_to_resolve.request.mission_id != mission_id
            ):
                raise ValueError("会话中的人工审批决定与请求不一致")
            approval_to_resolve.decision = HitlDecision.model_validate(
                {key: value for key, value in event.payload.items() if key != "request_id"}
            )
    return [
        _Mission(records[key], plans.get(key), by_mission[key], generation, initial_seed)
        for key, (generation, initial_seed) in ordered.items()
    ]


class _ReplayApp(EmbodiedApp):
    """保留已落盘的任务计划，复用现有技能、审批与安全执行链。"""

    recorded_plan: tuple[SkillStep, ...] | None = None

    def _plan(self, record: MissionRecord, control: MissionControl) -> MissionPlan:
        if self.recorded_plan is None:
            raise ValueError("原任务未生成可复现的技能计划")
        return MissionPlan(
            self.recorded_plan,
            "route_fallback",
            reasoning_summary="使用源会话已记录的技能计划。",
        )


def _same_action(original: ActionPayload, current: ActionPayload) -> bool:
    return original.model_dump(exclude=_TRANSIENT_ACTION_FIELDS) == current.model_dump(
        exclude=_TRANSIENT_ACTION_FIELDS
    )


def _run_mission(app: _ReplayApp, mission: _Mission) -> dict[str, Any]:
    source = mission.record
    app.recorded_plan = mission.plan
    record = app.missions.submit(
        source.instruction, skill_name=source.skill_name, inputs=source.inputs
    )
    app.events.publish(
        "replay_mission_source",
        {"source_mission_id": source.mission_id, "source_status": source.status},
        mission_id=record.mission_id,
    )
    deadline = time.monotonic() + 60
    while record.status not in _FINISHED:
        sequence = app.events.sequence
        for request in app.hitl.pending():
            if request.mission_id != record.mission_id:
                continue
            approval = mission.approvals.popleft() if mission.approvals else None
            if (
                approval is None
                or approval.decision is None
                or not _same_action(approval.request.action, request.action)
            ):
                reason = "缺少与复现动作匹配的原会话人工审批，已停止任务"
                app.events.publish(
                    "replay_hitl_blocked",
                    {"request_id": request.request_id, "reason": reason},
                    mission_id=record.mission_id,
                )
                app.missions.cancel(record.mission_id, reason=reason)
                app.hitl.wake()
                break
            app.hitl.resolve(request.request_id, approval.decision)
        record = app.missions.get(record.mission_id)
        if record.status in _FINISHED:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("等待仿真复现任务结束超时")
        app.events.since(sequence, timeout_s=remaining)
        record = app.missions.get(record.mission_id)
    return {
        **record.model_dump(mode="json", exclude={"steps"}),
        "source_mission_id": source.mission_id,
        "source_status": source.status,
        "unapplied_approvals": len(mission.approvals),
    }


def reproduce_session(
    session_dir: Path,
    output_root: Path,
    *,
    app_spec: AppSpec | None = None,
    app_path: Path | None = None,
) -> dict[str, Any]:
    """从事件日志提取任务、审批与扰动，在独立的本地仿真会话中重新执行。"""
    if app_spec is not None and app_path is not None:
        raise ValueError("请只指定一个受信任的应用配置来源")
    session_dir = session_dir.resolve()
    output_root = output_root.resolve()
    if output_root.is_relative_to(session_dir):
        raise ValueError("仿真复现输出目录不能位于原会话内")

    events = _read_session(session_dir)
    starts = [event for event in events if event.type == "app_started"]
    if len(starts) != 1 or starts[0] != events[0]:
        raise ValueError("复现需要以单条 app_started 开始的会话日志")
    logged = AppSpec.model_validate(starts[0].payload.get("app"))
    missions = _read_missions(events, logged.driver.seed)
    if not missions:
        raise ValueError("原会话没有已经开始执行的任务")

    trusted, source_path = _trusted_config(logged, app_spec, app_path)
    spec = _safe_spec(logged, trusted, output_root)
    app = _ReplayApp(spec, skills=SkillRegistry(), source_path=source_path)
    app.start()
    try:
        disturbances = {
            name: value for name, value in spec.driver.kwargs.items() if name in _FAKE_DISTURBANCES
        }
        origin = {
            "source_session_id": events[0].session_id,
            "source_stage": logged.stage,
            "source_driver": logged.driver.name,
            "task_id": logged.driver.task_id,
            "seed": spec.driver.seed,
            "disturbances": disturbances,
        }
        app.events.publish("replay_started", origin)
        simulated = []
        generation = 0
        for mission in missions:
            if mission.scene_generation != generation:
                app.reset_simulation({"seed": mission.seed})
                generation = mission.scene_generation
            simulated.append(_run_mission(app, mission))
        return {
            **origin,
            "session_id": app.events.session_id,
            "session_dir": str(app.events.session_dir),
            "missions": simulated,
        }
    finally:
        app.stop()
