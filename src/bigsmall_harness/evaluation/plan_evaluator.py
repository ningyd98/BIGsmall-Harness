"""确定性计划评测：完成率、失败恢复惩罚 RSR 与不可逆步骤核验。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RECOVERY_CAP_S = 60.0


@dataclass(frozen=True)
class PlanStepRecord:
    step_id: str
    status: str
    duration_s: float = 0.0
    irreversible: bool = False
    resubmitted: bool = False
    effects_verified: bool = False
    recovery_s: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == "SUCCEEDED" and self.effects_verified


@dataclass(frozen=True)
class PlanEvaluation:
    plan_id: str
    steps: tuple[PlanStepRecord, ...]
    physical_success: bool
    completed_resubmissions: int
    total_recovery_s: float
    completion_fraction: float
    rsr: float
    notes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "physical_success": self.physical_success,
            "completed_fraction": round(self.completion_fraction, 6),
            "completed_resubmissions": self.completed_resubmissions,
            "total_recovery_s": round(self.total_recovery_s, 6),
            "rsr": round(self.rsr, 6),
            "notes": list(self.notes),
            "steps": [
                {
                    "step_id": step.step_id,
                    "status": step.status,
                    "duration_s": step.duration_s,
                    "irreversible": step.irreversible,
                    "resubmitted": step.resubmitted,
                    "effects_verified": step.effects_verified,
                    "recovery_s": step.recovery_s,
                }
                for step in self.steps
            ],
            "metadata": self.metadata,
        }


def robust_success(
    *,
    physical_success: bool,
    completion_fraction: float,
    total_recovery_s: float,
    recovery_cap_s: float = RECOVERY_CAP_S,
) -> float:
    """RSR = 成功 × (Rcap / (Rcap + 恢复秒)) × 完成率。"""
    if not physical_success:
        return 0.0
    completion = max(0.0, min(1.0, completion_fraction))
    recovery = max(0.0, float(total_recovery_s))
    if recovery_cap_s <= 0:
        raise ValueError("recovery_cap_s 必须大于零")
    penalty = recovery_cap_s / (recovery_cap_s + recovery)
    return round(completion * penalty, 6)


def evaluate_plan(
    *,
    plan_id: str,
    steps: tuple[PlanStepRecord, ...],
    physical_success: bool,
    completed_resubmissions: int,
    recovery_cap_s: float = RECOVERY_CAP_S,
) -> PlanEvaluation:
    if not steps:
        raise ValueError("计划至少需要一个步骤")
    total_recovery = sum(max(0.0, step.recovery_s) for step in steps)
    completed = sum(1 for step in steps if step.succeeded)
    completion_fraction = completed / len(steps)
    notes: list[str] = []
    if completed_resubmissions:
        notes.append(f"IRREVERSIBLE_RESUBMISSION={completed_resubmissions}")
    if any(step.irreversible and step.resubmitted for step in steps):
        notes.append("COMMITTED_STEP_REPLAYED")
    if not physical_success:
        notes.append("PHYSICAL_SUCCESS_FALSE")
    rsr = robust_success(
        physical_success=physical_success,
        completion_fraction=completion_fraction,
        total_recovery_s=total_recovery,
        recovery_cap_s=recovery_cap_s,
    )
    return PlanEvaluation(
        plan_id=plan_id,
        steps=steps,
        physical_success=physical_success,
        completed_resubmissions=completed_resubmissions,
        total_recovery_s=round(total_recovery, 6),
        completion_fraction=round(completion_fraction, 6),
        rsr=rsr,
        notes=tuple(notes),
        metadata={"recovery_cap_s": recovery_cap_s},
    )


def evaluate_trace_file(
    *,
    plan_id: str,
    events_path: Path,
    physical_success: bool,
    completed_resubmissions: int = 0,
) -> PlanEvaluation:
    """从 bench trace 的 ``step_executed`` 事件重建确定性计划评价。"""
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("event") != "step_executed":
            continue
        step_id = str(event.get("step_id") or event.get("skill_name") or event["action_id"])
        previous = records.get(step_id, {})
        accepted = bool(event.get("accepted"))
        duration = float(previous.get("duration_s", 0.0)) + float(
            event.get("duration_s", event.get("sim_time_s", 0.0)) or 0.0
        )
        records[step_id] = {
            **previous,
            "status": "SUCCEEDED" if accepted else "FAILED",
            "duration_s": duration,
            "irreversible": bool(event.get("irreversible", previous.get("irreversible", False))),
            "effects_verified": bool(
                event.get("edge_verdict", {}).get("satisfied", accepted)
                if isinstance(event.get("edge_verdict"), dict)
                else accepted
            ),
        }
    steps = tuple(
        PlanStepRecord(
            step_id=step_id,
            status=str(record.get("status", "FAILED")),
            duration_s=float(record.get("duration_s", 0.0)),
            irreversible=bool(record.get("irreversible", False)),
            effects_verified=bool(record.get("effects_verified", False)),
        )
        for step_id, record in records.items()
    )
    return evaluate_plan(
        plan_id=plan_id,
        steps=steps,
        physical_success=physical_success,
        completed_resubmissions=completed_resubmissions,
    )
