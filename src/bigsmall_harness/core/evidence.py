"""G3 Observation-Plan Consistency Gate (AoI + 3D uncertainty + completion-time motion bound)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypeGuard


@dataclass(frozen=True)
class VisualEvidence:
    observation_id: str
    calibration_version: str
    captured_at: datetime
    geometric_error_bound_m: float | None
    motion_bound_m_s: float | None
    identity_status: Literal["CONFIRMED", "UNKNOWN", "INVALID"]
    sensor_status: Literal["VALID", "UNKNOWN", "INVALID"]
    available_sensors: tuple[str, ...] = ("overhead_rgbd", "proprio")


@dataclass(frozen=True)
class ActionEvidenceContract:
    evidence: VisualEvidence
    expected_duration_s: float
    allowed_error_m: float
    sensor_requirements: Sequence[str]
    plan_version: int
    command_seq: int
    context_hash: str
    ordinary_ttl_s: float = 2.0


@dataclass(frozen=True)
class EvidenceVerdict:
    status: Literal["VALID", "INVALID", "UNKNOWN"]
    reasons: tuple[str, ...]
    bound_at_completion_m: float | None = None


def finite_coordinates(raw: object, dimensions: int) -> tuple[float, ...] | None:
    if not isinstance(raw, (tuple, list)) or len(raw) != dimensions:
        return None
    if any(type(value) not in (int, float) for value in raw):
        return None
    try:
        coordinates = tuple(float(value) for value in raw)
    except OverflowError:
        return None
    return coordinates if all(math.isfinite(value) for value in coordinates) else None


def _number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _aware(value: object) -> TypeGuard[datetime]:
    return (
        isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    )


def _base_validation(
    contract: ActionEvidenceContract,
    now: datetime,
    current_context_hash: str,
    calibration_version: str,
) -> tuple[EvidenceVerdict | None, float | None]:
    ev = contract.evidence
    if any(type(v) is not int or v < 0 for v in (contract.plan_version, contract.command_seq)):
        return EvidenceVerdict("INVALID", ("action_version_or_sequence_invalid",)), None
    if not contract.context_hash or contract.context_hash != current_context_hash:
        return EvidenceVerdict("INVALID", ("context_mismatch",)), None
    if not ev.observation_id or not ev.calibration_version:
        return EvidenceVerdict("UNKNOWN", ("observation_or_calibration_missing",)), None
    if ev.calibration_version != calibration_version:
        return EvidenceVerdict("UNKNOWN", ("calibration_mismatch",)), None
    if not _aware(now) or not _aware(ev.captured_at):
        return EvidenceVerdict("UNKNOWN", ("acquisition_clock_missing",)), None
    age = (now - ev.captured_at).total_seconds()
    if age < 0:
        return EvidenceVerdict("INVALID", ("future_observation",)), None
    if ev.identity_status == "INVALID" or ev.sensor_status == "INVALID":
        return EvidenceVerdict("INVALID", ("identity_or_sensor_invalid",)), None
    if ev.identity_status != "CONFIRMED" or ev.sensor_status != "VALID":
        return EvidenceVerdict("UNKNOWN", ("identity_or_sensor_unknown",)), None
    if not set(contract.sensor_requirements).issubset(set(ev.available_sensors)):
        return EvidenceVerdict("UNKNOWN", ("required_sensor_unavailable",)), None
    if (
        not _number(contract.expected_duration_s)
        or contract.expected_duration_s < 0
        or not _number(contract.allowed_error_m)
        or contract.allowed_error_m <= 0
        or not _number(contract.ordinary_ttl_s)
        or contract.ordinary_ttl_s <= 0
    ):
        return EvidenceVerdict("UNKNOWN", ("action_or_ttl_bound_missing",)), None
    if age > contract.ordinary_ttl_s:
        return EvidenceVerdict("INVALID", ("ordinary_ttl_expired",)), None
    return None, age


def validate_evidence(
    contract: ActionEvidenceContract,
    now: datetime,
    current_context_hash: str,
    calibration_version: str,
) -> EvidenceVerdict:
    base, age = _base_validation(contract, now, current_context_hash, calibration_version)
    if base is not None:
        return base
    assert age is not None
    ev = contract.evidence
    if (
        not _number(ev.geometric_error_bound_m)
        or ev.geometric_error_bound_m < 0
        or not _number(ev.motion_bound_m_s)
        or ev.motion_bound_m_s < 0
    ):
        return EvidenceVerdict("UNKNOWN", ("geometric_or_motion_bound_missing",))
    bound = float(ev.geometric_error_bound_m) + float(ev.motion_bound_m_s) * (
        age + float(contract.expected_duration_s)
    )
    if bound <= contract.allowed_error_m:
        return EvidenceVerdict("VALID", ("completion_bound_within_tolerance",), bound)
    return EvidenceVerdict("INVALID", ("completion_bound_exceeds_tolerance",), bound)


def validate_b3(
    contract: ActionEvidenceContract,
    now: datetime,
    current_context_hash: str,
    calibration_version: str,
) -> EvidenceVerdict:
    """B3 baseline gate: keeps version/context/sensor/TTL checks, ablates dynamic error bound."""
    base, _ = _base_validation(contract, now, current_context_hash, calibration_version)
    return base if base is not None else EvidenceVerdict("VALID", ("b3_base_checks_passed",))
