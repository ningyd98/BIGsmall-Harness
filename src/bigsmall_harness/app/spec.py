"""具身应用声明及本地配置覆盖。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from bigsmall_harness.core.safety import SimToRealStage
from bigsmall_harness.middleware.consistency_gate import GateAblationMode
from bigsmall_harness.middleware.scheduler import CollaborationMode
from bigsmall_harness.models.gateway import ModelProfile
from bigsmall_harness.skills import SkillStep

type PlanningMode = Literal["llm_first", "edge_only", "routes_first", "routes_only"]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DriverSpec(ConfigModel):
    name: str = "fake_arm"
    transport: Literal["inprocess", "subprocess"] | None = None
    task_id: str | None = None
    seed: int = Field(default=0, ge=0)
    kwargs: dict[str, Any] = Field(default_factory=dict)


class PerceptionSpec(ConfigModel):
    edge_scene_profile: str | None = None
    geometric_error_bound_m: float = Field(default=0.0021, ge=0, allow_inf_nan=False)
    motion_bound_m_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    sensor_requirements: tuple[str, ...] = ("overhead_rgbd",)


class MiddlewareSpec(ConfigModel):
    gate_mode: GateAblationMode = "full"
    pause_world_during_thinking: bool = False
    network_rtt_ms: float = Field(default=0, ge=0, allow_inf_nan=False)
    network_loss_rate: float = Field(default=0, ge=0, le=1, allow_inf_nan=False)
    collaboration_mode: CollaborationMode = "ETEAC"
    max_cloud_calls: int = Field(default=20, ge=0)
    max_tokens: int = Field(default=500_000, ge=1)
    max_local_retries: int = Field(default=2, ge=0, le=10)
    approval_simulation_hold_s: float = Field(default=0, ge=0, allow_inf_nan=False)


class HitlSpec(ConfigModel):
    require_all_actions: bool = False
    autonomous_skills: tuple[str, ...] = ()
    timeout_s: float = Field(default=30, gt=0, allow_inf_nan=False)


class MissionRoute(ConfigModel):
    keywords: tuple[str, ...] = Field(min_length=1)
    steps: tuple[SkillStep, ...] = Field(min_length=1)


class PolicyDefinition(ConfigModel):
    name: str = Field(min_length=1)
    policy_id: str | None = Field(default=None, min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
    fast_hz: float = Field(default=20, ge=10, le=50)
    slow_hz: float = Field(default=1, ge=0.2, le=2)
    max_steps: int = Field(default=100, ge=1, le=1000)

    @property
    def key(self) -> str:
        return self.policy_id or self.name


class AppSpec(ConfigModel):
    name: str = "具身应用工作站"
    description: str = ""
    version: str = "1.0.0"
    driver: DriverSpec = Field(default_factory=DriverSpec)
    perception: PerceptionSpec = Field(default_factory=PerceptionSpec)
    skills: tuple[str, ...] = ("observe_workspace", "hold_position")
    skill_file: Path | None = None
    mission_routes: tuple[MissionRoute, ...] = ()
    planning_mode: PlanningMode = "routes_first"
    allow_route_fallback: bool = True
    attach_camera_frame: bool = False
    models: tuple[ModelProfile, ...] = ()
    policies: tuple[PolicyDefinition, ...] = ()
    middleware: MiddlewareSpec = Field(default_factory=MiddlewareSpec)
    safety_profile: str = "default"
    stage: SimToRealStage = "simulation"
    icl_package_dir: Path | None = None
    hitl: HitlSpec = Field(default_factory=HitlSpec)
    session_root: Path = Path("sessions")

    @classmethod
    def from_yaml(cls, path: Path, *, profile: Path | None = None) -> AppSpec:
        base = path.resolve().parent
        raw = _read_mapping(path)
        if profile is not None:
            overlay = _read_mapping(profile)
            previous_driver = raw.get("driver", {})
            next_driver = overlay.get("driver", {})
            raw = _merge(raw, overlay)
            if (
                isinstance(previous_driver, dict)
                and isinstance(next_driver, dict)
                and "name" in next_driver
                and next_driver["name"] != previous_driver.get("name", DriverSpec().name)
            ):
                raw["driver"] = next_driver
        for name in ("skill_file", "icl_package_dir", "session_root"):
            if name in raw and raw[name] is not None:
                raw[name] = base / Path(raw[name])
        return cls.model_validate(raw)


def _read_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ValueError(f"配置文件需要 YAML 键值对象：{path}")
    return raw


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        previous = merged.get(key)
        merged[key] = (
            _merge(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return merged
