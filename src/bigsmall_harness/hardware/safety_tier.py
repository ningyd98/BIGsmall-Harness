"""Four-tier Sim2Real safety state machine; default LOCKED."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum


class HardwareSafetyTier(StrEnum):
    SIM_ONLY = "SIM_ONLY"
    MOVEIT_DRY_RUN = "MOVEIT_DRY_RUN"
    REAL_SHADOW_MONITOR = "REAL_SHADOW_MONITOR"
    REAL_LOW_SPEED_GATED = "REAL_LOW_SPEED_GATED"


@dataclass(frozen=True)
class SafetyGateConfig:
    real_motion_dispatch_enabled: bool = False
    hardware_execution_gate: str = "LOCKED"
    max_joint_speed_rad_s: float = 0.15
    max_hand_eye_residual_m: float = 0.003
    require_estop_heartbeat: bool = True
    require_operator_confirmation: bool = True
    min_battery_percent: float = 25.0


@dataclass(frozen=True)
class SafetyGateDecision:
    allowed: bool
    tier: HardwareSafetyTier
    reasons: tuple[str, ...]
    hardware_execution_gate: str = "LOCKED"


class HardwareExecutionGate:
    """State machine; no motion dispatch is possible unless explicitly unlocked."""

    def __init__(self, config: SafetyGateConfig | None = None) -> None:
        self.config = config or SafetyGateConfig()
        env_enabled = os.environ.get("REAL_MOTION_DISPATCH_ENABLED", "false").lower() == "true"
        env_tier = os.environ.get("HARDWARE_SAFETY_TIER", "SIM_ONLY")
        self._enabled = bool(self.config.real_motion_dispatch_enabled or env_enabled)
        self._tier = HardwareSafetyTier(env_tier) if env_tier else HardwareSafetyTier.SIM_ONLY
        self._gate = "LOCKED"

    @property
    def tier(self) -> HardwareSafetyTier:
        return self._tier

    @property
    def gate(self) -> str:
        return self._gate

    @property
    def dispatch_enabled(self) -> bool:
        return self._enabled

    def set_tier(self, tier: HardwareSafetyTier) -> None:
        self._tier = tier

    def request_dispatch(
        self,
        *,
        estop_heartbeat: bool,
        joint_speed_rad_s: float,
        hand_eye_residual_m: float,
        operator_token: str | None,
        battery_percent: float = 100.0,
    ) -> SafetyGateDecision:
        reasons: list[str] = []
        if not self._enabled:
            reasons.append("REAL_MOTION_DISPATCH_ENABLED=false")
        if self._tier != HardwareSafetyTier.REAL_LOW_SPEED_GATED:
            reasons.append("tier_not_REAL_LOW_SPEED_GATED")
        if self.config.require_estop_heartbeat and not estop_heartbeat:
            reasons.append("estop_heartbeat_missing")
        if joint_speed_rad_s > self.config.max_joint_speed_rad_s:
            reasons.append("joint_speed_limit")
        if hand_eye_residual_m >= self.config.max_hand_eye_residual_m:
            reasons.append("hand_eye_residual")
        if self.config.require_operator_confirmation and not operator_token:
            reasons.append("operator_confirmation_missing")
        if battery_percent < self.config.min_battery_percent:
            reasons.append("battery_below_minimum")
        allowed = not reasons
        self._gate = "UNLOCKED" if allowed else "LOCKED"
        return SafetyGateDecision(allowed, self._tier, tuple(reasons), self._gate)
