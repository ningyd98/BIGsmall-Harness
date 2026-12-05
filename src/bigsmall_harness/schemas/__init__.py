"""Versioned schemas for BIGsmall-Harness manifests, envelopes, and episode results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bigsmall_harness.schemas.evaluation_metrics import (
    BudgetLedger,
    CostROIRow,
    EpisodeMetrics,
    HolmBonferroniTable,
    HypothesisSpec,
    MethodAggregate,
    MTLVerdict,
    PairedTestResult,
)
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
from bigsmall_harness.schemas.scene_spec import (
    CORE_SCENE_IDS,
    DUAL_ARM_SCENE_IDS,
    SINGLE_ARM_SCENE_IDS,
    OODConfig,
    SceneObjectSpec,
    SceneSpec,
    SceneSuiteSpec,
    SceneZoneSpec,
    object_color_rgba,
)


def export_json_schemas(output_dir: Path, *, include_app: bool = False) -> dict[str, Path]:
    """Write canonical JSON Schema documents for external validation and tooling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, dict[str, Any]] = {
        "benchmark_manifest.v1.json": BenchmarkManifestV1.model_json_schema(),
        "interaction_envelope.v1.json": InteractionEnvelopeV1.model_json_schema(),
        "episode_result.v1.json": EpisodeResultV1.model_json_schema(),
        "scene_spec.v1.json": SceneSpec.model_json_schema(),
        "scene_suite.v1.json": SceneSuiteSpec.model_json_schema(),
        "episode_metrics.v1.json": EpisodeMetrics.model_json_schema(),
    }
    if include_app:
        from pydantic import TypeAdapter

        from bigsmall_harness.app import AppSpec, MissionRecord, StudioEvent
        from bigsmall_harness.drivers import DriverHealth, EmbodimentCapabilities
        from bigsmall_harness.perception import WorldState
        from bigsmall_harness.policies import PolicyCapabilities, PolicyRequest, PolicyStepOutput
        from bigsmall_harness.skills import SkillSpec, SkillStep

        mapping.update(
            {
                "app_spec.v1.json": AppSpec.model_json_schema(),
                "mission_record.v1.json": MissionRecord.model_json_schema(),
                "embodiment_capabilities.v1.json": EmbodimentCapabilities.model_json_schema(),
                "driver_health.v1.json": DriverHealth.model_json_schema(),
                "skill_spec.v1.json": TypeAdapter(SkillSpec).json_schema(),
                "skill_step.v1.json": TypeAdapter(SkillStep).json_schema(),
                "policy_capabilities.v1.json": PolicyCapabilities.model_json_schema(),
                "policy_request.v1.json": PolicyRequest.model_json_schema(),
                "policy_step_output.v1.json": PolicyStepOutput.model_json_schema(),
                "world_state.v1.json": WorldState.model_json_schema(),
                "studio_event.v1.json": StudioEvent.model_json_schema(),
            }
        )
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
    "BudgetLedger",
    "CORE_SCENE_IDS",
    "CostROIRow",
    "DUAL_ARM_SCENE_IDS",
    "AggregationKind",
    "AssetSpec",
    "BenchmarkManifestV1",
    "BenchmarkTaskSpec",
    "CameraFramePayload",
    "CapabilitiesSpec",
    "EnvelopeKind",
    "EpisodeResultV1",
    "EpisodeMetrics",
    "ErrorDenominatorKind",
    "EvaluationSpec",
    "HolmBonferroniTable",
    "HypothesisSpec",
    "InteractionEnvelopeV1",
    "MTLVerdict",
    "MethodAggregate",
    "OODConfig",
    "ObservationPayload",
    "PairedTestResult",
    "ProvenanceRecord",
    "ResourceSpec",
    "SINGLE_ARM_SCENE_IDS",
    "SceneObjectSpec",
    "SceneSpec",
    "SceneSuiteSpec",
    "SceneZoneSpec",
    "StepFeedback",
    "TransportKind",
    "export_json_schemas",
    "object_color_rgba",
]
