"""Aggregate multi-agent matrix runs into thesis-ready JSON and Markdown comparison tables."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from bigsmall_harness.core.statistics import wilson_ci_95
from bigsmall_harness.schemas import EpisodeResultV1


def build_matrix_report(
    results_root: Path,
    run_id: str,
    *,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Group all case results in a matrix run by agent_id and compute CIs + cost metrics."""
    cases_dir = results_root.resolve() / run_id / "cases"
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"cases directory not found: {cases_dir}")

    grouped: dict[str, list[EpisodeResultV1]] = defaultdict(list)
    for res_file in sorted(cases_dir.glob("*/result.json")):
        rec = EpisodeResultV1.model_validate_json(res_file.read_text(encoding="utf-8"))
        grouped[rec.provenance.agent_id].append(rec)

    rows: list[dict[str, Any]] = []
    for agent_id in sorted(grouped):
        recs = grouped[agent_id]
        n = len(recs)
        succ = sum(1 for r in recs if r.physical_success)
        ci_lo, ci_hi = wilson_ci_95(succ, n)
        rows.append(
            {
                "agent_id": agent_id,
                "cases": n,
                "succeeded": succ,
                "errors": sum(1 for r in recs if r.status == "ERROR"),
                "success_rate": round(succ / n, 4) if n else 0.0,
                "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "mean_score": round(sum(r.score for r in recs) / n, 4) if n else 0.0,
                "mean_sim_s": round(sum(r.sim_duration_s for r in recs) / n, 3) if n else 0.0,
                "mean_wall_s": round(sum(r.wall_duration_s for r in recs) / n, 3) if n else 0.0,
                "mean_steps": round(sum(r.steps_executed for r in recs) / n, 2) if n else 0.0,
                "mean_action_ctrl_steps": (
                    round(
                        sum(int(r.native_metrics.get("action_control_steps", 0)) for r in recs) / n,
                        1,
                    )
                    if n
                    else 0.0
                ),
                "mean_eef_path_m": (
                    round(
                        sum(float(r.native_metrics.get("total_eef_path_m", 0.0)) for r in recs) / n,
                        3,
                    )
                    if n
                    else 0.0
                ),
                "mean_cloud_calls": round(sum(r.cloud_requests for r in recs) / n, 2) if n else 0.0,
                "mean_edge_calls": round(sum(r.edge_requests for r in recs) / n, 2) if n else 0.0,
                "mean_tokens": (
                    round(sum(r.prompt_tokens + r.completion_tokens for r in recs) / n, 1)
                    if n
                    else 0.0
                ),
                "context_compressions": sum(
                    int(r.native_metrics.get("context_compressions", 0)) for r in recs
                ),
                "parse_errors": sum(int(r.native_metrics.get("parse_errors", 0)) for r in recs),
                "safety_blocks": sum(int(r.native_metrics.get("safety_blocks", 0)) for r in recs),
                "gate_rejections": sum(r.gate_rejections for r in recs),
                "local_recoveries": sum(r.local_recoveries for r in recs),
                "safety_violations": sum(1 for r in recs if r.safety_violation),
                "completed_resubmissions": sum(r.completed_resubmissions for r in recs),
            }
        )

    lines = [
        f"# Matrix Evaluation Report: `{run_id}`",
        "",
        (
            "| Agent | Success | 95% Wilson CI | Mean Sim (s) | Mean Wall (s) "
            "| Cloud Calls | Edge Calls | Mean Tokens | Ctrl Steps | Gate Rej "
            "| Safety Blocks | Safety Viol | Resubmits |"
        ),
        "| :--- | :---: | :---: |" + " ---: |" * 10,
    ]
    for row in rows:
        lo, hi = row["wilson_95_ci"]
        lines.append(
            f"| `{row['agent_id']}` | {row['succeeded']}/{row['cases']} "
            f"({row['success_rate'] * 100:.1f}%) | [{lo:.3f}, {hi:.3f}] | "
            f"{row['mean_sim_s']:.2f} | {row['mean_wall_s']:.2f} | "
            f"{row['mean_cloud_calls']:.2f} | {row['mean_edge_calls']:.2f} | "
            f"{row['mean_tokens']:.0f} | {row['mean_action_ctrl_steps']:.1f} | "
            f"{row['gate_rejections']} | {row['safety_blocks']} | "
            f"{row['safety_violations']} | {row['completed_resubmissions']} |"
        )
    markdown = "\n".join(lines) + "\n"
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(markdown, encoding="utf-8")

    payload: dict[str, Any] = {"run_id": run_id, "agents": rows, "markdown": markdown}
    out_json = results_root.resolve() / run_id / "matrix_report.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
