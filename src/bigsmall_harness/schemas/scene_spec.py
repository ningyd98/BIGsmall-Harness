"""v1.3 泛化仿真场景声明：Core 9 场景、四维 OOD 与配对随机化契约。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SceneFamily = Literal["single_arm", "dual_arm"]
SceneShape = Literal[
    "box",
    "cylinder",
    "rod",
    "bowl",
    "drawer",
    "platform",
    "laptop_base",
    "laptop_lid",
    "kettle",
    "cup",
    "bead",
    "power_strip",
    "plug",
]
OODDimension = Literal["OOD-1", "OOD-2", "OOD-3", "OOD-4"]
OOD_MODE = Literal["none", "OOD-1", "OOD-2", "OOD-3", "OOD-4", "ALL"]

CORE_SCENE_IDS: tuple[str, ...] = (
    "S-A1",
    "S-A2",
    "S-A3",
    "S-B1",
    "S-C1",
    "S-C2",
    "S-D1",
    "S-D2",
    "S-D3",
)
SINGLE_ARM_SCENE_IDS: tuple[str, ...] = CORE_SCENE_IDS[:6]
DUAL_ARM_SCENE_IDS: tuple[str, ...] = CORE_SCENE_IDS[6:]
EVERYDAY_SINGLE_SCENE_IDS: tuple[str, ...] = ("S-F1", "S-F2", "S-F3")
EVERYDAY_DUAL_SCENE_IDS: tuple[str, ...] = ("S-F1b", "S-F2b", "S-F3b")
EVERYDAY_SCENE_IDS = EVERYDAY_SINGLE_SCENE_IDS + EVERYDAY_DUAL_SCENE_IDS
ALL_SCENE_IDS = CORE_SCENE_IDS + EVERYDAY_SCENE_IDS
SCENE_VARIANTS: dict[str, tuple[str, ...]] = {
    "S-A3": ("S-A3a", "S-A3b"),
    "S-D2": ("S-D2-support",),
}


class OODConfig(BaseModel):
    """四维确定性域随机化。所有采样均由同一个 seed 派生，跨方法严格配对。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: OOD_MODE = "none"
    object_scale: tuple[float, float] = (0.8, 1.25)
    mass_scale: tuple[float, float] = (0.6, 1.4)
    friction: tuple[float, float] = (0.35, 1.1)
    distractor_count: tuple[int, int] = (3, 6)
    texture_choices: tuple[str, ...] = ("wood", "checker", "white_gloss", "dark_gray")
    light_scale: tuple[float, float] = (0.5, 1.6)
    depth_noise_m: tuple[float, float] = (0.003, 0.010)
    depth_dropout: tuple[float, float] = (0.05, 0.20)
    language_variant: int = Field(default=0, ge=0, le=4)

    def active(self) -> bool:
        return self.mode != "none"

    def dimensions(self) -> tuple[OODDimension, ...]:
        if self.mode == "ALL":
            return ("OOD-1", "OOD-2", "OOD-3", "OOD-4")
        if self.mode == "none":
            return ()
        return (self.mode,)  # type: ignore[return-value]


class SceneObjectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    color: str = Field(pattern=r"^[a-z_]+$")
    shape: SceneShape = "box"
    size_m: tuple[float, float, float] = (0.045, 0.045, 0.045)
    position_m: tuple[float, float, float] = (0.48, 0.0, 0.045)
    yaw_rad: float = 0.0
    mass_kg: float = Field(default=0.08, gt=0.0)
    friction: float = Field(default=0.8, ge=0.0)
    graspable: bool = True
    movable: bool = True


class SceneZoneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    zone_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    color: str = Field(pattern=r"^[a-z_]+$")
    kind: Literal["tray", "basket", "goal", "support", "handover"] = "goal"
    center_m: tuple[float, float, float] = (0.48, 0.0, 0.0)
    size_m: tuple[float, float, float] = (0.16, 0.16, 0.08)


class SceneSpec(BaseModel):
    """单个 (scene_id, seed, OOD) 的可复现实验声明。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    scene_id: str = Field(min_length=1)
    family: SceneFamily
    seed: int = Field(ge=0)
    ood: OODConfig = Field(default_factory=OODConfig)
    instruction: str = Field(min_length=1)
    objects: tuple[SceneObjectSpec, ...] = Field(default_factory=tuple)
    zones: tuple[SceneZoneSpec, ...] = Field(default_factory=tuple)
    cameras: tuple[str, ...] = ("overhead_rgbd",)
    max_steps: int = Field(default=40, ge=1)
    success_tolerance_m: float = Field(default=0.015, gt=0.0)
    stability_window_s: float = Field(default=0.5, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_scene(self) -> SceneSpec:
        ids = [obj.entity_id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("场景实体 ID 必须唯一")
        zone_ids = [zone.zone_id for zone in self.zones]
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError("场景区域 ID 必须唯一")
        if self.family == "single_arm" and len(self.cameras) < 2:
            raise ValueError("单臂场景至少需要 overhead_rgbd 与 wrist_rgb 两个视角")
        if self.family == "dual_arm" and len(self.cameras) < 3:
            raise ValueError("双臂场景必须提供三视角")
        return self


class SceneSuiteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    suite_id: str = "core9-v1"
    scenes: tuple[SceneSpec, ...] = Field(min_length=1)
    pairing_key: str = "scene_id:seed:ood"
    preregistered_hypotheses: tuple[str, ...] = (
        "PT-1",
        "PT-2",
        "PT-3",
        "PT-4",
        "PT-5",
        "PT-6",
        "PT-7",
        "PT-8",
    )


def object_color_rgba(color: str) -> tuple[float, float, float, float]:
    """在线可观测颜色到渲染色，不包含任何物体身份真值。"""
    palette = {
        "red": (0.82, 0.12, 0.10, 1.0),
        "blue": (0.10, 0.25, 0.85, 1.0),
        "green": (0.10, 0.65, 0.22, 1.0),
        "yellow": (0.95, 0.78, 0.08, 1.0),
        "orange": (0.95, 0.42, 0.08, 1.0),
        "purple": (0.55, 0.20, 0.75, 1.0),
        "cyan": (0.10, 0.70, 0.78, 1.0),
        "gray": (0.38, 0.38, 0.40, 1.0),
        "wood": (0.55, 0.36, 0.18, 1.0),
        "white": (0.92, 0.92, 0.90, 1.0),
        "black": (0.06, 0.06, 0.07, 1.0),
    }
    return palette.get(color, (0.5, 0.5, 0.5, 1.0))
