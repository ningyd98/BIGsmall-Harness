"""Online scene estimates for the application and middleware."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from bigsmall_harness.core.clock import ClockDomain


class EntityState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    position_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    bbox_2d: tuple[int, int, int, int] | None = None
    velocity_m_s: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = (0.0, 0.0, 0.0)
    position_uncertainty_m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    observed_at_s: float = Field(ge=0.0, allow_inf_nan=False)
    source_camera: str = Field(min_length=1)


class SceneGraph(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: dict[str, EntityState] = Field(default_factory=dict)
    predicates: dict[str, bool] = Field(default_factory=dict)


class WorldState(SceneGraph):
    state_id: str = Field(min_length=1)
    clock_domain: ClockDomain
    timestamp_s: float = Field(ge=0.0, allow_inf_nan=False)
    proprio: dict[str, Any] = Field(default_factory=dict)
    observation_id: str = Field(min_length=1)
    geometric_error_bound_m: float = Field(default=0.0021, ge=0.0, allow_inf_nan=False)
    motion_bound_m_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
