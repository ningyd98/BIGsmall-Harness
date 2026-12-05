#!/usr/bin/env python3
"""Exp 10：5 种子 MuJoCo 轨迹导出与跨引擎可用性核验。"""

from __future__ import annotations

import json
from pathlib import Path

from bigsmall_harness.evaluation.experiment_runner import (
    BudgetPolicy,
    ExperimentRunner,
)
from bigsmall_harness.evaluation.rerun_export import export_trajectory_rerun
from bigsmall_harness.evaluation.runner import load_agent_preset


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    results = repo / "results" / "v13" / "exp10"
    results.mkdir(parents=True, exist_ok=True)
    sibling = repo.parent / "BIGsmall"
    isaac = sibling / "cache" / "isaac-sim-6.0" / "bin" / "python"
    moveit = sibling / "cache" / "mamba" / "envs" / "bigsmall-ros2-jazzy-moveit"
    availability = {
        "mujoco": (sibling / ".venv/bin/python").is_file(),
        "moveit2": moveit.is_dir(),
        "isaac_sim": isaac.is_file(),
        "isaac_vram_exclusive": True,
        "note": "MoveIt/Isaac 需要独占运行时；MuJoCo 轨迹先落盘，跨引擎核验保留状态。",
    }
    (results / "availability.json").write_text(
        json.dumps(availability, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    preset = load_agent_preset(repo / "configs/agents/v13_M_edge_local.yaml")
    runner = ExperimentRunner(results_root=results, adapter_kwargs={"ood_mode": "none"})
    summary = runner.run(
        experiment="Exp10-MuJoCo",
        run_id="exp10_mujoco_5seeds",
        presets=(preset,),
        task_ids=("S-A1",),
        seeds_by_task={"S-A1": (2026128100, 2026128101, 2026128102, 2026128103, 2026128104)},
        budget=BudgetPolicy(cap_usd=0.01),
    )
    exported = []
    for events in sorted((results / "exp10_mujoco_5seeds" / "cases").glob("*/trace/events.jsonl")):
        out = events.parent.parent / "trajectory.rrd"
        exported.append(str(export_trajectory_rerun(events, out)))
    report = {
        "availability": availability,
        "mujoco_summary": summary,
        "rerun_exports": exported,
        "cross_engine_status": "MuJoCo 完成；MoveIt/Isaac 需独占运行时，未在云端批量实验期间启动。",
    }
    (results / "exp10_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
