"""Deterministic SafetyShield middleware for motion, wrist loads and visual spill limits."""

from __future__ import annotations

import math
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Capsule:
    """三维胶囊体；用于双臂全连杆预演，不依赖仿真器真值。"""

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    radius_m: float = 0.02

    @property
    def midpoint(self) -> tuple[float, float, float]:
        return (
            (self.start[0] + self.end[0]) / 2.0,
            (self.start[1] + self.end[1]) / 2.0,
            (self.start[2] + self.end[2]) / 2.0,
        )


def _sub(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def capsule_distance(first: Capsule, second: Capsule) -> float:
    """两胶囊表面最小距离；负值表示侵入。"""
    d1 = _sub(first.end, first.start)
    d2 = _sub(second.end, second.start)
    r = _sub(first.start, second.start)
    a = _dot(d1, d1)
    e = _dot(d2, d2)
    f = _dot(d2, r)
    if a <= 1e-12 and e <= 1e-12:
        return _norm(_sub(first.start, second.start)) - first.radius_m - second.radius_m
    if a <= 1e-12:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = _dot(d1, r)
        if e <= 1e-12:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = _dot(d1, d2)
            denominator = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denominator)) if denominator > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    p1 = (first.start[0] + d1[0] * s, first.start[1] + d1[1] * s, first.start[2] + d1[2] * s)
    p2 = (second.start[0] + d2[0] * t, second.start[1] + d2[1] * t, second.start[2] + d2[2] * t)
    return _norm(_sub(p1, p2)) - first.radius_m - second.radius_m


def _interpolate(first: Capsule, second: Capsule, fraction: float) -> Capsule:
    def blend(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            a[0] + (b[0] - a[0]) * fraction,
            a[1] + (b[1] - a[1]) * fraction,
            a[2] + (b[2] - a[2]) * fraction,
        )

    return Capsule(
        blend(first.start, second.start),
        blend(first.end, second.end),
        first.radius_m + (second.radius_m - first.radius_m) * fraction,
    )


def preflight_dual_arm(
    *,
    left_current: tuple[Capsule, ...],
    right_current: tuple[Capsule, ...],
    left_target: tuple[Capsule, ...],
    right_target: tuple[Capsule, ...],
    handover: bool = False,
    step_m: float = 0.01,
) -> tuple[bool, float]:
    """以 1 cm 步长预演双臂全连杆胶囊距离；返回 (安全, 最小间距)。"""
    if not (left_current and right_current and left_target and right_target):
        return False, 0.0
    if len(left_current) != len(left_target) or len(right_current) != len(right_target):
        return False, 0.0
    length = max(
        _norm(_sub(left_target[0].start, left_current[0].start)),
        _norm(_sub(right_target[0].start, right_current[0].start)),
    )
    steps = max(2, int(math.ceil(length / max(0.001, step_m))) + 1)
    threshold = 0.020 if handover else 0.040
    minimum = math.inf
    for index in range(steps):
        fraction = index / (steps - 1)
        left = tuple(
            _interpolate(current, target, fraction)
            for current, target in zip(left_current, left_target, strict=True)
        )
        right = tuple(
            _interpolate(current, target, fraction)
            for current, target in zip(right_current, right_target, strict=True)
        )
        for first in left:
            for second in right:
                gap = capsule_distance(first, second)
                minimum = min(minimum, gap)
                if gap < threshold:
                    return False, round(minimum, 6)
    return True, round(minimum, 6)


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

    def __init__(
        self, *, limits: SafetyLimits | None = None, enable_ft_shield: bool = True
    ) -> None:
        self._config = build_safety_config(limits)
        self._ft_enabled = enable_ft_shield
        self._blocks = 0
        self._ft_shield_blocks = 0

    @property
    def config(self) -> SafetyConfig:
        return self._config

    @property
    def blocks(self) -> int:
        return self._blocks

    @property
    def ft_shield_blocks(self) -> int:
        return self._ft_shield_blocks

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

        dual = ctx.metadata.get("dual_arm_preflight")
        if isinstance(dual, dict) and dual.get("safe") is False:
            return self._block(
                "BIMANUAL_CAPSULE_SEPARATION_VIOLATION",
                "SAFE_STOP",
                metadata={"min_distance_m": dual.get("min_distance_m")},
            )
        if ctx.action.kind != "abstain" and self._ft_enabled:
            ft_block = self._check_wrist_loads(ctx)
            if ft_block is not None:
                return ft_block

        ratio = ctx.observation.online_spill_ratio
        if ratio is not None and ratio > limits.max_spill_ratio:
            skill_names = (
                ctx.action.skill_name,
                *(item.get("skill_name") for item in ctx.action.chunk),
            )
            if any(isinstance(name, str) and name.upper() == "POUR_LIQUID" for name in skill_names):
                return self._block(
                    "SPILL_LIMIT_EXCEEDED",
                    metadata={"online_spill_ratio": ratio, "limit_ratio": limits.max_spill_ratio},
                )

        return MiddlewareDecision(
            middleware=self.name,
            outcome="ALLOW",
            metadata={"policy_hash": self._config.policy_hash},
        )

    def _check_wrist_loads(self, ctx: ActionContext) -> MiddlewareDecision | None:
        limits = self._config.limits
        for position, wrench in (
            ("primary", ctx.observation.wrist_wrench_nm),
            ("secondary", ctx.observation.secondary_wrist_wrench_nm),
        ):
            if wrench is None:
                continue
            force_n = math.hypot(*wrench[:3])
            torque_nm = math.hypot(*wrench[3:])
            if force_n > limits.max_wrist_force_n:
                self._ft_shield_blocks += 1
                return self._block(
                    "FORCE_LIMIT_EXCEEDED",
                    metadata={
                        "wrist_sensor": position,
                        "wrist_force_n": force_n,
                        "limit_n": limits.max_wrist_force_n,
                    },
                )
            if torque_nm > limits.max_wrist_torque_nm:
                self._ft_shield_blocks += 1
                return self._block(
                    "TORQUE_LIMIT_EXCEEDED",
                    metadata={
                        "wrist_sensor": position,
                        "wrist_torque_nm": torque_nm,
                        "limit_nm": limits.max_wrist_torque_nm,
                    },
                )
        return None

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
