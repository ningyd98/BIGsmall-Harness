"""G3 Observation-Plan Consistency Gate middleware wrapping edge/evidence/validator.py."""

from __future__ import annotations

import math
from typing import Literal

from bigsmall_harness.core.clock import RealtimeClock, sim_time_to_utc
from bigsmall_harness.core.evidence import (
    ActionEvidenceContract,
    VisualEvidence,
    finite_coordinates,
    validate_b3,
    validate_evidence,
)
from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
)
from bigsmall_harness.schemas import ObservationPayload
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS
from bigsmall_harness.skills.everyday_steps import EVERYDAY_SKILL_SPECS

GateAblationMode = Literal["full", "b3", "no_uncertainty", "no_time_validity"]
_HANDOVER_SKILLS = frozenset({"HANDOVER", "BIMANUAL_HANDOVER", "GRASP_HANDOVER"})
# 这些高层技能在执行时重新读取在线感知；动作本身不携带冻结的笛卡尔坐标，
# 因此 G3 不应按旧的几何证据拦截，否则会与“在线重解析”语义冲突。
_ONLINE_RESOLVED_SKILLS = frozenset(
    {
        "SCAN",
        "PICK",
        "PLACE",
        "STACK",
        "TRACK_PICK",
        "OPEN_DRAWER",
        "PULL_DRAWER",
        "CLOSE_DRAWER",
        "OPEN_LID",
        "CLOSE_LID",
        "REINSTRUCT",
        "ABSTAIN",
        "BIMANUAL_SORT",
        "BIMANUAL_SUPPORT",
        "BIMANUAL_HANDOVER",
        "BIMANUAL_PICK",
        "BIMANUAL_PLACE",
        "HOLD_SUPPORT",
        "RIGHT_PICK",
        "RIGHT_PLACE",
        "RELEASE_SUPPORT",
        "LEFT_PICK_ROD",
        "RIGHT_HANDOVER",
    }
)


def _observed_target_displacement(
    source: ObservationPayload,
    current: ObservationPayload,
    *,
    entity_id: str | None = None,
) -> float | None:
    """按在线实体绑定估计观测-执行间隙的位移，不读取任何仿真真值。"""
    if any(obs.active_effects.get("holding_object") is True for obs in (source, current)):
        return 0.0
    if entity_id is not None:
        origin_map = source.metadata.get("online_entities")
        current_map = current.metadata.get("online_entities")
        if not isinstance(origin_map, dict) or not isinstance(current_map, dict):
            return None
        origin_entry = origin_map.get(entity_id)
        current_entry = current_map.get(entity_id)
        if not isinstance(origin_entry, dict) or not isinstance(current_entry, dict):
            return None
        origin = finite_coordinates(origin_entry.get("position_m"), 3)
        latest = finite_coordinates(current_entry.get("position_m"), 3)
        return math.dist(origin, latest) if origin is not None and latest is not None else None
    key = "online_target_center_m"
    if key not in source.metadata and key not in current.metadata:
        return 0.0
    origin = finite_coordinates(source.metadata.get(key), 3)
    latest = finite_coordinates(current.metadata.get(key), 3)
    return math.dist(origin, latest) if origin is not None and latest is not None else None


def adaptive_epsilon_m(action_kind: str, skill_name: str | None, requested_m: float) -> float:
    """常规 12 mm、交接 8 mm；GRASP 的夹爪跨度容差保留显式上限。"""
    skill = (skill_name or "").upper()
    if skill in _HANDOVER_SKILLS or action_kind == "handover":
        return min(float(requested_m), 0.008)
    if skill == "GRASP":
        # 已对准的夹爪允许在钳口跨度内吸收部分遮挡，显式容差不得被 12 mm 截断。
        return min(float(requested_m), 0.040)
    return min(float(requested_m), 0.012)


class ConsistencyGateMiddleware(HarnessMiddleware):
    """Validates observation age, 3D uncertainty, and completion-time drift before dispatch."""

    name = "consistency_gate"

    def __init__(
        self,
        *,
        mode: GateAblationMode = "full",
        default_geometric_error_m: float = 0.0021,
        default_motion_bound_m_s: float = 0.0,
        sensor_requirements: tuple[str, ...] = ("overhead_rgbd",),
    ) -> None:
        self._mode = mode
        self._default_error_m = default_geometric_error_m
        self._default_motion_m_s = default_motion_bound_m_s
        self._sensors = sensor_requirements
        self._realtime = RealtimeClock()
        self._rejections = 0

    @property
    def rejections(self) -> int:
        return self._rejections

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        if ctx.action.kind in {"observe", "hold", "stop", "abstain"}:
            return MiddlewareDecision(middleware=self.name, outcome="ALLOW")
        skill_name = (ctx.action.skill_name or "").upper()
        if (
            ctx.action.kind == "skill"
            and (
                skill_name in _ONLINE_RESOLVED_SKILLS
                or (ctx.task_id in EVERYDAY_SCENE_IDS and skill_name in EVERYDAY_SKILL_SPECS)
            )
            and ctx.action.target_pose is None
            and ctx.action.delta_pose is None
            and not ctx.action.chunk
        ):
            return MiddlewareDecision(
                middleware=self.name,
                outcome="ALLOW",
                reasons=("ONLINE_RESOLVED_SYMBOLIC_SKILL",),
                metadata={"verdict": "ALLOW", "online_resolved": True},
            )

        source = ctx.source_observation or ctx.observation
        now_obs = ctx.observation
        sim_time = now_obs.clock_domain == "SIM_TIME_V1"
        now_dt = sim_time_to_utc(now_obs.sim_time_s) if sim_time else self._realtime.now_utc()
        source_dt = sim_time_to_utc(source.sim_time_s) if sim_time else source.captured_at
        captured_dt = now_dt if self._mode == "no_time_validity" else source_dt
        geo_err = (
            0.0
            if self._mode == "no_uncertainty"
            else (
                ctx.geometric_error_bound_m
                if ctx.geometric_error_bound_m is not None
                else self._default_error_m
            )
        )
        motion = (
            ctx.motion_bound_m_s if ctx.motion_bound_m_s is not None else self._default_motion_m_s
        )
        ttl_s = 1e9 if self._mode == "no_time_validity" else ctx.action.ordinary_ttl_s
        epsilon_m = adaptive_epsilon_m(
            ctx.action.kind, ctx.action.skill_name, ctx.action.allowed_error_m
        )
        arm_id = ctx.arm_id or ctx.action.arm
        entity_id = ctx.target_entity_id or ctx.action.target_entity_id
        identity = source.identity_status
        if identity != "INVALID" and now_obs.identity_status != "CONFIRMED":
            identity = now_obs.identity_status
        sensor = source.sensor_status
        if sensor != "INVALID" and now_obs.sensor_status != "VALID":
            sensor = now_obs.sensor_status
        if (
            entity_id is not None
            or ctx.action.target_object == "target"
            or ctx.action.target_entity_id is not None
        ) and sensor == "VALID":
            # 静止物体也可能已远离计划观测位置；按实体绑定累计位移。
            bound_entity = entity_id or ctx.action.target_entity_id
            displacement = _observed_target_displacement(source, now_obs, entity_id=bound_entity)
            if displacement is None:
                sensor = "UNKNOWN"
            else:
                geo_err += displacement

        evidence = VisualEvidence(
            observation_id=source.observation_id,
            calibration_version=source.calibration_version,
            captured_at=captured_dt,
            geometric_error_bound_m=geo_err,
            motion_bound_m_s=motion,
            identity_status=identity,
            sensor_status=sensor,
            available_sensors=tuple(
                name for name in source.available_sensors if name in now_obs.available_sensors
            ),
        )
        contract = ActionEvidenceContract(
            evidence=evidence,
            expected_duration_s=ctx.action.expected_duration_s,
            allowed_error_m=epsilon_m,
            sensor_requirements=self._sensors,
            plan_version=ctx.action.plan_version,
            command_seq=ctx.action.command_seq,
            context_hash=ctx.action.source_context_hash or source.context_hash,
            ordinary_ttl_s=ttl_s,
        )

        if self._mode == "b3":
            verdict = validate_b3(
                contract,
                now_dt,
                now_obs.context_hash,
                now_obs.calibration_version,
            )
        else:
            verdict = validate_evidence(
                contract,
                now_dt,
                now_obs.context_hash,
                now_obs.calibration_version,
            )

        if verdict.status == "VALID":
            return MiddlewareDecision(
                middleware=self.name,
                outcome="ALLOW",
                reasons=verdict.reasons,
                metadata={
                    "verdict": verdict.status,
                    "bound_at_completion_m": verdict.bound_at_completion_m,
                    "mode": self._mode,
                    "epsilon_m": epsilon_m,
                    "arm_id": arm_id,
                    "target_entity_id": entity_id,
                },
            )

        self._rejections += 1
        return MiddlewareDecision(
            middleware=self.name,
            outcome="REJECT",
            reasons=verdict.reasons,
            metadata={
                "verdict": verdict.status,
                "bound_at_completion_m": verdict.bound_at_completion_m,
                "mode": self._mode,
                "epsilon_m": epsilon_m,
                "arm_id": arm_id,
                "target_entity_id": entity_id,
            },
        )
