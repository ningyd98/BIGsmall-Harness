"""仿真控制面和测试替身共用的故障参数契约。"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

FaultType = Literal[
    "TARGET_MOTION",
    "OBJECT_SLIP",
    "FRICTION_VARIATION",
    "PAYLOAD_MASS_VARIATION",
    "CAMERA_NOISE",
    "CLEAR_CAMERA_NOISE",
]


class _StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    @classmethod
    def from_payload(cls, payload: object) -> Self:
        try:
            return cls.model_validate(payload)
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_url=False)
            issues = [
                ".".join(map(str, error["loc"])) or str(error.get("ctx", {}).get("error", "请求体"))
                for error in errors
            ]
            raise ValueError(f"仿真参数无效（{'、'.join(issues)}）") from None


class _TargetMotion(_StrictPayload):
    speed_m_s: float = Field(ge=0, le=0.04)
    direction_y: float = 1.0
    duration_s: float = Field(default=5, gt=0)

    @model_validator(mode="after")
    def check_direction(self) -> _TargetMotion:
        if self.direction_y not in (-1.0, 1.0):
            raise ValueError("direction_y 必须为 +1 或 -1")
        return self


class _Friction(_StrictPayload):
    friction_coefficient: float = Field(default=0.2, ge=0)


class _PayloadMass(_StrictPayload):
    object_mass_kg: float = Field(default=0.25, gt=0)


class _CameraNoise(_StrictPayload):
    depth_noise_m: float = Field(default=0.0, ge=0, le=0.05)
    invalid_depth_fraction: float = Field(default=0.0, ge=0, le=0.85)


_PARAMETER_MODELS: dict[FaultType, type[_StrictPayload]] = {
    "TARGET_MOTION": _TargetMotion,
    "OBJECT_SLIP": _StrictPayload,
    "FRICTION_VARIATION": _Friction,
    "PAYLOAD_MASS_VARIATION": _PayloadMass,
    "CAMERA_NOISE": _CameraNoise,
    "CLEAR_CAMERA_NOISE": _StrictPayload,
}


class SimulationFaultUpdate(_StrictPayload):
    network_rtt_ms: float | None = Field(default=None, ge=0, le=2000)
    network_loss_rate: float | None = Field(default=None, ge=0, le=0.3)
    pause_world_during_thinking: bool | None = None
    fault_type: FaultType | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_changes(self) -> SimulationFaultUpdate:
        if any(getattr(self, name) is None for name in self.model_fields_set):
            raise ValueError("指定的故障或网络参数不能为空")
        if self.fault_type is not None:
            self.parameters = (
                _PARAMETER_MODELS[self.fault_type].from_payload(self.parameters).model_dump()
            )
        elif "parameters" in self.model_fields_set or not self.model_fields_set:
            raise ValueError("请指定要变更的网络设置，或提供故障类型和参数")
        return self


class SimulationReset(_StrictPayload):
    seed: int | None = Field(default=None, ge=0)
