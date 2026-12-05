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

GateAblationMode = Literal["full", "b3", "no_uncertainty", "no_time_validity"]


def _observed_target_displacement(
    source: ObservationPayload, current: ObservationPayload
) -> float | None:
    key = "online_target_center_m"
    if any(obs.active_effects.get("holding_object") is True for obs in (source, current)):
        return 0.0
    if key not in source.metadata and key not in current.metadata:
        return 0.0
    origin = finite_coordinates(source.metadata.get(key), 3)
    latest = finite_coordinates(current.metadata.get(key), 3)
    return math.dist(origin, latest) if origin is not None and latest is not None else None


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
        if ctx.action.kind in {"observe", "hold", "stop"}:
            return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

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
        identity = source.identity_status
        if identity != "INVALID" and now_obs.identity_status != "CONFIRMED":
            identity = now_obs.identity_status
        sensor = source.sensor_status
        if sensor != "INVALID" and now_obs.sensor_status != "VALID":
            sensor = now_obs.sensor_status
        if ctx.action.target_object == "target" and sensor == "VALID":
            # A stopped object can still be far from where the plan observed it.
            displacement = _observed_target_displacement(source, now_obs)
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
            allowed_error_m=ctx.action.allowed_error_m,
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
            },
        )
