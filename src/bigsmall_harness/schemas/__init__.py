"""Versioned schemas for BIGsmall-Harness manifests, envelopes, and episode results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bigsmall_harness.schemas.models import (
    ActionKind,
    ActionPayload,
    AggregationKind,
    AssetSpec,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CameraFramePayload,
    CapabilitiesSpec,
    EnvelopeKind,
    EpisodeResultV1,
    ErrorDenominatorKind,
    EvaluationSpec,
    InteractionEnvelopeV1,
    ObservationPayload,
    ProvenanceRecord,
    ResourceSpec,
    StepFeedback,
    TransportKind,
)


def export_json_schemas(output_dir: Path) -> dict[str, Path]:
    """Write canonical JSON Schema documents for external validation and tooling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, dict[str, Any]] = {
        "benchmark_manifest.v1.json": BenchmarkManifestV1.model_json_schema(),
        "interaction_envelope.v1.json": InteractionEnvelopeV1.model_json_schema(),
        "episode_result.v1.json": EpisodeResultV1.model_json_schema(),
    }
    written: dict[str, Path] = {}
    for filename, schema in mapping.items():
        path = output_dir / filename
        path.write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written[filename] = path
    return written


__all__ = [
    "ActionKind",
    "ActionPayload",
    "AggregationKind",
    "AssetSpec",
    "BenchmarkManifestV1",
    "BenchmarkTaskSpec",
    "CameraFramePayload",
    "CapabilitiesSpec",
    "EnvelopeKind",
    "EpisodeResultV1",
    "ErrorDenominatorKind",
    "EvaluationSpec",
    "InteractionEnvelopeV1",
    "ObservationPayload",
    "ProvenanceRecord",
    "ResourceSpec",
    "StepFeedback",
    "TransportKind",
    "export_json_schemas",
]
