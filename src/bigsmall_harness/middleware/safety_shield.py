"""Deterministic SafetyShield middleware enforcing workspace, velocity, delta, and e-stop bounds."""

from __future__ import annotations

import math

from bigsmall_harness.core.safety import SafetyConfig, SafetyLimits, build_safety_config
from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
)

FORBIDDEN_BYPASS_KEYS: frozenset[str] = frozenset(
    {"disable_safety", "bypass_safety", "ignore_collision", "force_execute"}
)


class SafetyShieldMiddleware(HarnessMiddleware):
    """Unbypassable deterministic pre-dispatch safety gate."""

    name = "safety_shield"

    def __init__(self, *, limits: SafetyLimits | None = None) -> None:
        self._config = build_safety_config(limits)
        self._blocks = 0

    @property
    def config(self) -> SafetyConfig:
        return self._config

    @property
    def blocks(self) -> int:
        return self._blocks

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        if ctx.observation.estop_engaged:
            self._blocks += 1
            return MiddlewareDecision(
                middleware=self.name,
                outcome="SAFE_STOP",
                reasons=("EMERGENCY_STOP_ENGAGED",),
            )

        for key in FORBIDDEN_BYPASS_KEYS:
            if key in ctx.action.params:
                self._blocks += 1
                return MiddlewareDecision(
                    middleware=self.name,
                    outcome="SAFE_STOP",
                    reasons=(f"SAFETY_BYPASS_REJECTED:{key}",),
                )

        if ctx.action.kind in {"observe", "hold", "stop"}:
            return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

        limits = self._config.limits
        ws = limits.workspace
        poses_to_check: list[tuple[float, float, float]] = []
        deltas_to_check: list[tuple[float, float, float]] = []
        if ctx.action.target_pose is not None:
            poses_to_check.append(ctx.action.target_pose)
        if ctx.action.delta_pose is not None:
            deltas_to_check.append(ctx.action.delta_pose)
        for item in ctx.action.chunk:
            raw_pose = item.get("target_pose")
            if isinstance(raw_pose, (list, tuple)) and len(raw_pose) == 3:
                poses_to_check.append((float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2])))
            raw_delta = item.get("delta_pose")
            if isinstance(raw_delta, (list, tuple)) and len(raw_delta) == 3:
                deltas_to_check.append(
                    (float(raw_delta[0]), float(raw_delta[1]), float(raw_delta[2]))
                )

        for x, y, z in poses_to_check:
            if any(not math.isfinite(coord) for coord in (x, y, z)):
                self._blocks += 1
                return MiddlewareDecision(
                    middleware=self.name, outcome="REJECT", reasons=("NON_FINITE_POSE",)
                )
            if not (
                ws.x_min <= x <= ws.x_max
                and ws.y_min <= y <= ws.y_max
                and ws.z_min <= z <= ws.z_max
            ):
                self._blocks += 1
                return MiddlewareDecision(
                    middleware=self.name,
                    outcome="REJECT",
                    reasons=("WORKSPACE_BOUND_EXCEEDED",),
                    metadata={
                        "pose": [x, y, z],
                        "workspace": ws.model_dump(),
                        "policy_hash": self._config.policy_hash,
                    },
                )

        for dx, dy, dz in deltas_to_check:
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if not math.isfinite(norm) or norm > limits.max_delta_step_m:
                self._blocks += 1
                return MiddlewareDecision(
                    middleware=self.name,
                    outcome="REJECT",
                    reasons=("DELTA_STEP_EXCEEDS_LIMIT",),
                    metadata={"delta_norm_m": norm, "limit_m": limits.max_delta_step_m},
                )

        req_vel = ctx.action.params.get("tcp_velocity")
        if isinstance(req_vel, (int, float)) and float(req_vel) > limits.max_tcp_velocity:
            self._blocks += 1
            return MiddlewareDecision(
                middleware=self.name,
                outcome="REJECT",
                reasons=("TCP_VELOCITY_LIMIT_EXCEEDED",),
                metadata={"requested_velocity": float(req_vel), "limit": limits.max_tcp_velocity},
            )

        return MiddlewareDecision(
            middleware=self.name,
            outcome="ALLOW",
            metadata={"policy_hash": self._config.policy_hash},
        )
