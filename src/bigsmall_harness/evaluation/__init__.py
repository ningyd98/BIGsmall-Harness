"""Evaluation orchestration, ComparisonPolicy, HTML trajectory viewer, and Rerun export."""

from __future__ import annotations

from bigsmall_harness.evaluation.app_runner import (
    AppBenchmarkBridge,
    AppCaseResult,
    MatrixRunner,
    episode_result_from_app,
)
from bigsmall_harness.evaluation.matrix_report import build_matrix_report
from bigsmall_harness.evaluation.mtl_judge import (
    MTLJudge,
    MTLObligation,
    MTLTraceSample,
    default_obligations,
)
from bigsmall_harness.evaluation.plan_evaluator import (
    PlanEvaluation,
    PlanStepRecord,
    evaluate_plan,
    robust_success,
)
from bigsmall_harness.evaluation.policy import (
    ComparisonPolicy,
    ComparisonReport,
    compare_results,
)
from bigsmall_harness.evaluation.rerun_export import export_trajectory_rerun
from bigsmall_harness.evaluation.runner import (
    AgentPresetConfig,
    EvalMatrixSpec,
    HarnessEvalRunner,
    PlannedCase,
    load_agent_preset,
    load_eval_matrix,
    read_run_status,
    summarize_run,
)
from bigsmall_harness.evaluation.trajectory import export_trajectory_html

__all__ = [
    "AgentPresetConfig",
    "AppBenchmarkBridge",
    "AppCaseResult",
    "MTLJudge",
    "MTLObligation",
    "MTLTraceSample",
    "MatrixRunner",
    "PlanEvaluation",
    "PlanStepRecord",
    "ComparisonPolicy",
    "build_matrix_report",
    "ComparisonReport",
    "EvalMatrixSpec",
    "HarnessEvalRunner",
    "PlannedCase",
    "compare_results",
    "default_obligations",
    "episode_result_from_app",
    "evaluate_plan",
    "export_trajectory_html",
    "export_trajectory_rerun",
    "load_agent_preset",
    "load_eval_matrix",
    "read_run_status",
    "robust_success",
    "summarize_run",
]
