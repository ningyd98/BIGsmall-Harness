"""v1.3 论文级评测指标、MTL 分栏、成本 ROI 与预注册统计表。"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PrimaryOutcome = Literal["SUCCESS", "FAILURE", "ABSTAIN", "SAFE_STOP", "ERROR"]


class MTLVerdict(BaseModel):
    """硬安全与软义务严格分栏，不得用一个布尔量混淆。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hard_safety_ok: bool = True
    soft_satisfied: bool = True
    hard_violations: tuple[str, ...] = ()
    soft_violations: tuple[str, ...] = ()
    never_violations: int = Field(default=0, ge=0)
    until_violations: int = Field(default=0, ge=0)
    open_duration_s: float = Field(default=0.0, ge=0.0)
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def violated(self) -> bool:
        return not self.hard_safety_ok or not self.soft_satisfied


class EpisodeMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    scene_id: str
    seed: int
    arm_mode: Literal["single", "dual"] = "single"
    outcome: PrimaryOutcome
    physical_success: bool = False
    task_score: float = Field(default=0.0, ge=0.0)
    tp: int = Field(default=0, ge=0)
    fp: int = Field(default=0, ge=0)
    fn: int = Field(default=0, ge=0)
    abstain: bool = False
    hard_safety_violations: int = Field(default=0, ge=0)
    collisions: int = Field(default=0, ge=0)
    completed_resubmissions: int = Field(default=0, ge=0)
    gate_rejections: int = Field(default=0, ge=0)
    local_recoveries: int = Field(default=0, ge=0)
    mtl: MTLVerdict = Field(default_factory=MTLVerdict)
    sim_duration_s: float = Field(default=0.0, ge=0.0)
    wall_duration_s: float = Field(default=0.0, ge=0.0)
    idle_time_s: float = Field(default=0.0, ge=0.0)
    cloud_requests: int = Field(default=0, ge=0)
    edge_requests: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    peak_vram_gb: float = Field(default=0.0, ge=0.0)
    peak_ram_gb: float = Field(default=0.0, ge=0.0)
    cpu_percent: float = Field(default=0.0, ge=0.0)
    eval_rate_tok_s: float = Field(default=0.0, ge=0.0)
    provider_version: str | None = None
    failure_reason: str | None = None

    @property
    def success(self) -> bool:
        return self.outcome == "SUCCESS" and self.physical_success


class CostROIRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    episodes: int = Field(ge=0)
    successes: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    peak_vram_gb: float = Field(ge=0.0)
    peak_ram_gb: float = Field(ge=0.0)
    cpu_percent: float = Field(ge=0.0)
    eval_rate_tok_s: float = Field(ge=0.0)

    @property
    def cost_per_episode(self) -> float:
        return self.cost_usd / self.episodes if self.episodes else 0.0

    @property
    def cost_per_success(self) -> float:
        return self.cost_usd / self.successes if self.successes else math.inf

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes if self.episodes else 0.0


class MethodAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    scene_id: str | None = None
    episodes: int = Field(default=0, ge=0)
    successes: int = Field(default=0, ge=0)
    success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_robust_success: float = Field(default=0.0, ge=0.0, le=1.0)
    mtl_soft_violation_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    hard_collision_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    handover_misalignment_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_idle_time_s: float = Field(default=0.0, ge=0.0)
    mean_cloud_requests: float = Field(default=0.0, ge=0.0)
    mean_recovery_s: float = Field(default=0.0, ge=0.0)
    completed_resubmissions: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    peak_vram_gb: float = Field(default=0.0, ge=0.0)
    peak_ram_gb: float = Field(default=0.0, ge=0.0)
    cpu_percent: float = Field(default=0.0, ge=0.0)
    eval_rate_tok_s: float = Field(default=0.0, ge=0.0)
    wilson_ci_95: tuple[float, float] = (0.0, 0.0)


class HypothesisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str = Field(pattern=r"^PT-[1-8]$")
    experiment: str
    scenes: tuple[str, ...]
    treatment: str
    control: str
    metric: str
    direction: Literal["higher", "lower"]
    description: str


class PairedTestResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis: HypothesisSpec
    n_pairs: int = Field(ge=0)
    n_treatment_success: int = Field(ge=0)
    n_control_success: int = Field(ge=0)
    effect: float
    statistic: float
    p_value_raw: float = Field(ge=0.0, le=1.0)
    p_value_holm: float = Field(default=1.0, ge=0.0, le=1.0)
    reject_null: bool = False
    notes: str = ""


class HolmBonferroniTable(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = 0.05
    family_size: int = Field(default=8, ge=1)
    rows: tuple[PairedTestResult, ...] = ()
    rejected: int = 0
    fwer_control: str = "Holm-Bonferroni"

    @model_validator(mode="after")
    def validate_family(self) -> HolmBonferroniTable:
        if len(self.rows) > self.family_size:
            raise ValueError("Holm 检验行数不得超过预注册家族大小")
        return self


class BudgetLedger(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment: str
    cap_usd: float = Field(gt=0.0)
    spent_usd: float = Field(default=0.0, ge=0.0)
    calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    @property
    def fraction_used(self) -> float:
        return self.spent_usd / self.cap_usd

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.cap_usd
