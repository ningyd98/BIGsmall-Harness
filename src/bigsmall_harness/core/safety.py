"""Deterministic SafetyShield enforcing workspace, velocity, height, and LOCKED hardware gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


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
    workspace: WorkspaceBounds = Field(default_factory=WorkspaceBounds)
    hardware_execution_gate: str = "LOCKED"
    real_motion_dispatch_enabled: bool = False


NAMED_SAFETY_PROFILES: dict[str, SafetyLimits] = {
    "default": SafetyLimits(),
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
