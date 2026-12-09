"""Strict versioned schemas aligned with SenseNova-RoboRSI + BIGsmall world-clock contracts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from bigsmall_harness.core.clock import ClockDomain

TransportKind = Literal["inprocess", "http", "subprocess", "docker"]
ActionKind = Literal[
    "skill",
    "eef_pose",
    "directional_delta",
    "action_chunk",
    "code_as_policy",
    "hold",
    "observe",
    "stop",
    "abstain",
]
EnvelopeKind = Literal[
    "task",
    "start_result",
    "observation",
    "action",
    "hold",
    "episode_stop",
    "benchmark_query",
    "query_result",
    "step_result",
    "native_result",
    "evaluation_result",
    "error",
]
AggregationKind = Literal["case_mean", "task_weighted_success_rate", "task_weighted_mean"]
ErrorDenominatorKind = Literal["expected", "valid"]


class AssetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    version: str = Field(min_length=1)
    kind: Literal["file", "directory"] = "file"
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ResourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gpus: int = Field(default=0, ge=0)
    cpus: float = Field(default=2.0, gt=0)
    memory_mb: int = Field(default=2048, ge=128)
    startup_timeout_s: float = Field(default=60.0, gt=0)


class CapabilitiesSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_schema: dict[str, Any] = Field(default_factory=dict)
    observation_channels: tuple[str, ...] = ("rgb", "depth", "proprio")
    supported_action_kinds: tuple[ActionKind, ...] = (
        "skill",
        "eef_pose",
        "directional_delta",
        "action_chunk",
        "code_as_policy",
        "hold",
        "observe",
        "stop",
        "abstain",
    )
    supports_non_pausing_hold: bool = True


class EvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    success_metric: str = Field(default="physical_success", min_length=1)
    score_metric: str = Field(default="task_score", min_length=1)
    aggregation: AggregationKind = "case_mean"
    error_denominator: ErrorDenominatorKind = "expected"


class BenchmarkTaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    instruction: str = Field(min_length=1)
    max_steps: int = Field(ge=1)
    native: dict[str, Any] = Field(default_factory=dict)
    instructions_by_seed: dict[str, str] = Field(default_factory=dict)
    native_by_seed: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_seeds(self) -> BenchmarkTaskSpec:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("task seeds must be unique")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("task seeds must be nonnegative")
        return self


class BenchmarkManifestV1(BaseModel):
    """Benchmark declaration modeled on roborsi_benchmark_manifest.v1.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    benchmark: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    benchmark_version: str = Field(min_length=1)
    benchmark_commit: str = Field(default="0" * 40, pattern=r"^[0-9a-f]{40}$")
    adapter_version: str = Field(min_length=1)
    transport: TransportKind = "subprocess"
    runtime_profile: str = Field(default="core_mujoco", min_length=1)
    adapter_command: tuple[str, ...] = ()
    service_port: int = Field(default=0, ge=0, le=65535)
    image_repository: str | None = None
    image_digest: str | None = None
    clock_domain: ClockDomain = "SIM_TIME_V1"
    safety_profile: str = Field(default="default", min_length=1)
    assets_version: str = Field(default="v1", min_length=1)
    assets: tuple[AssetSpec, ...] = ()
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    capabilities: CapabilitiesSpec = Field(default_factory=CapabilitiesSpec)
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    tasks: tuple[BenchmarkTaskSpec, ...] = Field(min_length=1)

    def canonical_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CameraFramePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_id: str = Field(min_length=1)
    width: int = Field(ge=1, le=2048)
    height: int = Field(ge=1, le=2048)
    rgb_png_base64: str | None = Field(default=None, repr=False)
    depth_float32_base64: str | None = Field(default=None, repr=False)
    intrinsics: tuple[float, float, float, float] | None = None
    camera_to_world: tuple[float, ...] | None = None
    calibration_version: str | None = None


WristWrench = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class ObservationPayload(BaseModel):
    """Online-only observation surface. Ground-truth fields are structurally excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    sim_time_s: float = Field(ge=0.0, allow_inf_nan=False)
    wall_time_s: float = Field(ge=0.0, allow_inf_nan=False)
    clock_domain: ClockDomain = "SIM_TIME_V1"
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    context_hash: str = Field(min_length=1)
    calibration_version: str = Field(default="cal-v1", min_length=1)
    available_sensors: tuple[str, ...] = ("overhead_rgbd", "proprio")
    sensor_status: Literal["VALID", "UNKNOWN", "INVALID"] = "VALID"
    identity_status: Literal["CONFIRMED", "UNKNOWN", "INVALID"] = "CONFIRMED"
    tcp_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # TCP-frame load on the tool: force (N) followed by torque (N·m). The
    # primary wrench shares tcp_pose's arm; a second arm uses the secondary field.
    wrist_wrench_nm: WristWrench | None = None
    secondary_wrist_wrench_nm: WristWrench | None = None
    online_spill_ratio: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    gripper_open: bool = True
    gripper_finger_positions_m: tuple[float, float] = (0.04, -0.04)
    estop_engaged: bool = False
    cameras: tuple[CameraFramePayload, ...] = ()
    active_effects: dict[str, bool] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionPayload(BaseModel):
    """Unified dual-track action payload (skills, EEF poses, chunks, or safe CaP)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(min_length=1)
    kind: ActionKind
    step_id: str = Field(default="step-0", min_length=1)
    skill_name: str | None = None
    target_object: str | None = None
    target_pose: tuple[float, float, float] | None = None
    target_quat_wxyz: tuple[float, float, float, float] | None = None
    delta_pose: tuple[float, float, float] | None = None
    arm: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_-]*$")
    target_entity_id: str | None = Field(default=None, min_length=1)
    bimanual_targets: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    abstain: bool = False
    chunk: tuple[dict[str, Any], ...] = ()
    code_source: str | None = None
    hold_duration_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    expected_duration_s: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    allowed_error_m: float = Field(default=0.012, gt=0.0, allow_inf_nan=False)
    ordinary_ttl_s: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    plan_version: int = Field(default=1, ge=0)
    command_seq: int = Field(default=0, ge=0)
    source_observation_id: str | None = None
    source_context_hash: str | None = None
    irreversible: bool = False
    preconditions: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    params: dict[str, Any] = Field(default_factory=dict)


class StepFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepted: bool
    done: bool = False
    error_code: str | None = None
    message: str = ""
    physics_steps: int = Field(default=0, ge=0)
    sim_time_s: float = Field(ge=0.0, allow_inf_nan=False)
    safety_violation: bool = False
    observation: ObservationPayload | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class InteractionEnvelopeV1(BaseModel):
    """Wire protocol envelope modeled on roborsi_interaction_envelope.v1.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    kind: EnvelopeKind
    benchmark: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    request_id: str | None = None
    clock_domain: ClockDomain = "SIM_TIME_V1"
    sim_time_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    wall_time_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    payload: dict[str, Any] = Field(default_factory=dict)


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark: str
    manifest_sha256: str
    agent_id: str
    agent_config_sha256: str
    clock_domain: ClockDomain
    transport: TransportKind
    safety_profile: str
    icl_package_sha256: str | None = None
    git_commit: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class EpisodeResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    run_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    status: Literal["COMPLETED", "FAILED", "TIMEOUT", "SAFE_STOPPED", "ERROR"]
    physical_success: bool
    online_reported_complete: bool
    score: float = Field(ge=0.0, allow_inf_nan=False)
    safety_violation: bool = False
    completed_resubmissions: int = Field(default=0, ge=0)
    steps_executed: int = Field(default=0, ge=0)
    sim_duration_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    wall_duration_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cloud_requests: int = Field(default=0, ge=0)
    edge_requests: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    app_bytes: int = Field(default=0, ge=0)
    gate_rejections: int = Field(default=0, ge=0)
    local_recoveries: int = Field(default=0, ge=0)
    provider_version: str | None = None
    planner_source: str | None = None
    images_sent_count: int = Field(default=0, ge=0)
    moka_overlay_applied: bool = False
    camera_ids_used: list[str] = Field(default_factory=list)
    mj_step_count: int = Field(default=0, ge=0)
    hold_steps: int = Field(default=0, ge=0)
    render_frames: int = Field(default=0, ge=0)
    min_clearance_m: float | None = Field(default=None, allow_inf_nan=True)
    peak_wrist_force_n: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    peak_wrist_torque_nm: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    ft_shield_blocks: int = Field(default=0, ge=0)
    compliance_iterations: int = Field(default=0, ge=0)
    strict_success: bool | None = None
    lid_angle_deg: float | None = Field(default=None, allow_inf_nan=False)
    spill_ratio: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    beads_in_target_ratio: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    plug_insertion_depth_m: float | None = Field(default=None, allow_inf_nan=False)
    base_slip_m: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    cloud_prompt_tokens: int | None = Field(default=None, ge=0)
    cloud_completion_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    eval_rate_tok_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    peak_vram_gb: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    peak_ram_gb: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cpu_percent: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    failure_reason: str | None = None
    provenance: ProvenanceRecord
    native_metrics: dict[str, Any] = Field(default_factory=dict)
    trace_path: str | None = None
