"""Deterministic SafetyShield enforcing workspace, velocity, height, and LOCKED hardware gate."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from bigsmall_harness.core.clock import ClockDomain, ensure_hardware_clock_domain

SimToRealStage = Literal["simulation", "shadow", "dry_run", "supervised", "guarded_auto"]


class WorkspaceBounds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: str = "default-tabletop"
    x_min: float = -0.8
    x_max: float = 0.8
    y_min: float = -0.8
    y_max: float = 0.8
    z_min: float = -0.05
    z_max: float = 1.2


class SafetyLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = "1.0.0"
    max_tcp_velocity: float = Field(default=1.0, gt=0)
    max_joint_velocity: float = Field(default=2.0, gt=0)
    max_delta_step_m: float = Field(default=0.25, gt=0)
    max_wrist_force_n: float = Field(default=18.0, gt=0.0, allow_inf_nan=False)
    max_wrist_torque_nm: float = Field(default=3.5, gt=0.0, allow_inf_nan=False)
    max_spill_ratio: float = Field(default=0.15, ge=0.0, le=1.0, allow_inf_nan=False)
    workspace: WorkspaceBounds = Field(default_factory=WorkspaceBounds)
    hardware_execution_gate: str = "LOCKED"
    real_motion_dispatch_enabled: bool = False


class HardwareUnlockToken(BaseModel):
    """现场解锁材料。由驱动核对标定和看门狗，默认不下发运动。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calibration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    estop_watchdog_ms: int = Field(gt=0, strict=True)
    operator_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    confirmed_at_utc: AwareDatetime
    env_unlock_ack: Literal[True]


@dataclass(frozen=True)
class StageAccess:
    stage: SimToRealStage
    hardware_execution_gate: Literal["LOCKED", "UNLOCKED"] = "LOCKED"
    real_motion_dispatch_enabled: bool = False
    shadow_only: bool = False
    sent_to_hardware: bool = False
    requires_hitl: bool = False


class StagePromotionValidator:
    """逐级收紧发布约束。每次校验重新读取进程解锁确认。"""

    @staticmethod
    def validate(
        stage: SimToRealStage,
        clock_domain: ClockDomain,
        safety_limits: SafetyLimits,
        unlock_token: HardwareUnlockToken | None = None,
    ) -> StageAccess:
        if stage in ("simulation", "shadow", "dry_run"):
            return StageAccess(stage, shadow_only=stage == "shadow")
        if stage not in ("supervised", "guarded_auto"):
            raise ValueError(f"未知的发布阶段 {stage!r}")

        ensure_hardware_clock_domain(clock_domain)
        if (
            unlock_token is None
            or os.environ.get("BIGSMALL_ALLOW_REAL_HARDWARE") != "true"
            or safety_limits.hardware_execution_gate != "UNLOCKED"
            or not safety_limits.real_motion_dispatch_enabled
        ):
            raise ValueError("LOCKED：缺少明确的真机安全配置、环境确认或解锁令牌")
        token = HardwareUnlockToken.model_validate(unlock_token.model_dump())
        if stage == "guarded_auto" and token.estop_watchdog_ms > 500:
            raise ValueError("guarded_auto 的急停看门狗必须不超过 500 ms")
        workspace = safety_limits.workspace
        bounds = (
            (workspace.x_min, workspace.x_max),
            (workspace.y_min, workspace.y_max),
            (workspace.z_min, workspace.z_max),
        )
        speeds = (
            safety_limits.max_tcp_velocity,
            safety_limits.max_joint_velocity,
            safety_limits.max_delta_step_m,
        )
        if any(not math.isfinite(v) for v in speeds) or any(
            not math.isfinite(low) or not math.isfinite(high) or low >= high for low, high in bounds
        ):
            raise ValueError("LOCKED：真机速度、增量和工作空间需要有限的有效限制")
        return StageAccess(
            stage,
            hardware_execution_gate="UNLOCKED",
            real_motion_dispatch_enabled=True,
            requires_hitl=stage == "supervised",
        )


NAMED_SAFETY_PROFILES: dict[str, SafetyLimits] = {
    "default": SafetyLimits(),
    "strict_planning_only": SafetyLimits(policy_version="1.0.0-moveit-dry-run"),
    "tabletop_fake": SafetyLimits(
        policy_version="1.0.0-tabletop-fake",
        workspace=WorkspaceBounds(
            workspace_id="fake-arm-tabletop",
            x_min=0.1,
            x_max=0.8,
            y_min=-0.5,
            y_max=0.5,
            z_min=0.0,
            z_max=0.8,
        ),
    ),
    "libero": SafetyLimits(
        policy_version="1.0.0-libero",
        max_tcp_velocity=1.0,
        max_joint_velocity=2.0,
        max_delta_step_m=0.25,
        workspace=WorkspaceBounds(
            workspace_id="libero-tabletop",
            x_min=-0.65,
            x_max=0.65,
            y_min=-0.65,
            y_max=0.65,
            z_min=0.65,
            z_max=1.45,
        ),
        hardware_execution_gate="LOCKED",
        real_motion_dispatch_enabled=False,
    ),
}


def get_safety_limits(profile: str = "default") -> SafetyLimits:
    """Resolve a named deterministic SafetyLimits profile (hardware gate remains LOCKED)."""
    if profile not in NAMED_SAFETY_PROFILES:
        raise ValueError(
            f"unknown safety profile {profile!r}; available={sorted(NAMED_SAFETY_PROFILES)}"
        )
    return NAMED_SAFETY_PROFILES[profile]


@dataclass(frozen=True)
class SafetyConfig:
    limits: SafetyLimits
    policy_hash: str


def build_safety_config(limits: SafetyLimits | None = None) -> SafetyConfig:
    eff = limits or SafetyLimits()
    canonical = json.dumps(eff.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return SafetyConfig(limits=eff, policy_hash=digest)
