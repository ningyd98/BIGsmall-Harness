"""Self-contained BIGsmall core primitives (clock, network, G3 evidence, G4 recovery, safety)."""

from __future__ import annotations

from bigsmall_harness.core.clock import (
    SIM_EPOCH_UTC,
    ClockDomain,
    RealtimeClock,
    ensure_hardware_clock_domain,
    ensure_same_clock_domain,
    reject_sim_time_on_real_robot,
    sim_time_to_utc,
)
from bigsmall_harness.core.evidence import (
    ActionEvidenceContract,
    EvidenceVerdict,
    VisualEvidence,
    validate_b3,
    validate_evidence,
)
from bigsmall_harness.core.network import NetworkCostSnapshot, NetworkInjector, NetworkSchedule
from bigsmall_harness.core.recovery import (
    ActionNode,
    CompletedActionLedger,
    EffectDependencyPlanner,
    RecoveryPlan,
)
from bigsmall_harness.core.safety import (
    NAMED_SAFETY_PROFILES,
    HardwareUnlockToken,
    SafetyConfig,
    SafetyLimits,
    SimToRealStage,
    StageAccess,
    StagePromotionValidator,
    WorkspaceBounds,
    build_safety_config,
    get_safety_limits,
)
from bigsmall_harness.core.statistics import holm_adjust, paired_bootstrap_mean_diff, wilson_ci_95

__all__ = [
    "NAMED_SAFETY_PROFILES",
    "SIM_EPOCH_UTC",
    "ActionEvidenceContract",
    "ActionNode",
    "ClockDomain",
    "CompletedActionLedger",
    "EffectDependencyPlanner",
    "EvidenceVerdict",
    "HardwareUnlockToken",
    "NetworkCostSnapshot",
    "NetworkInjector",
    "NetworkSchedule",
    "RealtimeClock",
    "RecoveryPlan",
    "SafetyConfig",
    "SafetyLimits",
    "SimToRealStage",
    "StageAccess",
    "StagePromotionValidator",
    "VisualEvidence",
    "WorkspaceBounds",
    "build_safety_config",
    "ensure_hardware_clock_domain",
    "ensure_same_clock_domain",
    "get_safety_limits",
    "holm_adjust",
    "paired_bootstrap_mean_diff",
    "reject_sim_time_on_real_robot",
    "sim_time_to_utc",
    "validate_b3",
    "validate_evidence",
    "wilson_ci_95",
]
