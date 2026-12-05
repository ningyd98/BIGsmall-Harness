"""Deterministic SafetyShield middleware enforcing workspace, velocity, delta, and e-stop bounds."""

from __future__ import annotations

import math
from typing import Any, Literal

from bigsmall_harness.core.safety import SafetyConfig, SafetyLimits, build_safety_config
from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
)

FORBIDDEN_BYPASS_KEYS: frozenset[str] = frozenset(
    {"disable_safety", "bypass_safety", "ignore_collision", "force_execute"}
)

type Vector3 = tuple[float, float, float]


def _vector(raw: Any) -> Vector3 | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError("invalid motion vector")
    x, y, z = raw
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in raw):
        raise ValueError("invalid motion vector")
    return float(x), float(y), float(z)


def _velocity_ok(requested: Any, limit: float) -> bool:
    return requested is None or (
        isinstance(requested, (int, float)) and math.isfinite(requested) and abs(requested) <= limit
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
            return self._block("EMERGENCY_STOP_ENGAGED", "SAFE_STOP")
        for params in (ctx.action.params, *ctx.action.chunk):
            bypass = FORBIDDEN_BYPASS_KEYS.intersection(params)
            if bypass:
                return self._block(f"SAFETY_BYPASS_REJECTED:{min(bypass)}", "SAFE_STOP")

        if ctx.action.kind in {"observe", "hold", "stop"}:
            return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

        limits = self._config.limits
        ws = limits.workspace
        x, y, z = ctx.observation.tcp_pose[:3]
        first = {
            **ctx.action.params,
            "target_pose": ctx.action.target_pose,
            "delta_pose": ctx.action.delta_pose,
        }
        for item in (first, *ctx.action.chunk):
            if not _velocity_ok(item.get("tcp_velocity"), limits.max_tcp_velocity):
                return self._block("TCP_VELOCITY_LIMIT_EXCEEDED")
            if not _velocity_ok(item.get("joint_velocity"), limits.max_joint_velocity):
                return self._block("JOINT_VELOCITY_LIMIT_EXCEEDED")
            try:
                target = _vector(item.get("target_pose"))
                delta = _vector(item.get("delta_pose"))
            except (ValueError, OverflowError):
                return self._block("INVALID_MOTION_PAYLOAD")
            if target is not None and delta is not None:
                return self._block("INVALID_MOTION_PAYLOAD")
            if target is None and delta is None:
                continue
            if target is not None:
                x, y, z = target
            if delta is not None:
                norm = math.hypot(*delta)
                if not math.isfinite(norm) or norm > limits.max_delta_step_m:
                    return self._block(
                        "DELTA_STEP_EXCEEDS_LIMIT",
                        metadata={
                            "delta_norm_m": norm if math.isfinite(norm) else None,
                            "limit_m": limits.max_delta_step_m,
                        },
                    )
                dx, dy, dz = delta
                x, y, z = x + dx, y + dy, z + dz
            if not all(math.isfinite(coord) for coord in (x, y, z)):
                return self._block("NON_FINITE_POSE")
            if not (
                ws.x_min <= x <= ws.x_max
                and ws.y_min <= y <= ws.y_max
                and ws.z_min <= z <= ws.z_max
            ):
                return self._block(
                    "WORKSPACE_BOUND_EXCEEDED",
                    metadata={
                        "pose": [x, y, z],
                        "workspace": ws.model_dump(),
                        "policy_hash": self._config.policy_hash,
                    },
                )

        return MiddlewareDecision(
            middleware=self.name,
            outcome="ALLOW",
            metadata={"policy_hash": self._config.policy_hash},
        )

    def _block(
        self,
        reason: str,
        outcome: Literal["REJECT", "SAFE_STOP"] = "REJECT",
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MiddlewareDecision:
        self._blocks += 1
        return MiddlewareDecision(
            middleware=self.name, outcome=outcome, reasons=(reason,), metadata=metadata or {}
        )
