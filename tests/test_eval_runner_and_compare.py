from __future__ import annotations

from pathlib import Path

from bigsmall_harness.evaluation import (
    AgentPresetConfig,
    ComparisonPolicy,
    HarnessEvalRunner,
    compare_results,
    export_trajectory_html,
    read_run_status,
)
from bigsmall_harness.schemas import EpisodeResultV1


def test_eval_runner_dry_run_execute_resume_compare_and_trajectory_html(tmp_path: Path) -> None:
    results_root = tmp_path / "results"
    runner = HarnessEvalRunner(results_root=results_root, transport="inprocess")
    preset_ok = AgentPresetConfig(
        agent_id="scripted_v1",
        planner_kind="scripted_pick_place",
        max_turns=10,
    )
    preset_hold = AgentPresetConfig(
        agent_id="hold_v1",
        planner_kind="hold",
        max_turns=4,
    )

    plan = runner.run(
        run_id="dry-1",
        benchmark="fake_manipulation",
        presets=(preset_ok,),
        task_filter={"fake_pick_place"},
        seed_filter={0, 1},
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["total_cases"] == 2
    assert not (results_root / "dry-1").exists()

    summary1 = runner.run(
        run_id="run-1",
        benchmark="fake_manipulation",
        presets=(preset_ok,),
        task_filter={"fake_pick_place"},
        seed_filter={0, 1},
    )
    assert summary1["total_cases"] == 2
    assert summary1["succeeded_cases"] == 2
    assert summary1["safety_violations"] == 0
    assert summary1["completed_resubmissions"] == 0

    status = read_run_status(results_root, "run-1")
    assert status["success_rate"] == 1.0

    # Resume-from should reuse seed 0 & 1 and execute seed 2
    summary2 = runner.run(
        run_id="run-2",
        benchmark="fake_manipulation",
        presets=(preset_ok,),
        task_filter={"fake_pick_place"},
        seed_filter={0, 1, 2},
        resume_from="run-1",
    )
    assert summary2["total_cases"] == 3
    assert summary2["succeeded_cases"] == 3
    assert (
        results_root / "run-2" / "cases" / "scripted_v1__fake_pick_place__s0" / "reused_from.json"
    ).is_file()
    assert not (
        results_root / "run-2" / "cases" / "scripted_v1__fake_pick_place__s2" / "reused_from.json"
    ).exists()

    # Run hold agent on same task/seed and compare cleanly
    runner.run(
        run_id="run-hold",
        benchmark="fake_manipulation",
        presets=(preset_hold,),
        task_filter={"fake_pick_place"},
        seed_filter={0},
    )
    left = EpisodeResultV1.model_validate_json(
        (
            results_root / "run-hold" / "cases" / "hold_v1__fake_pick_place__s0" / "result.json"
        ).read_text(encoding="utf-8")
    )
    right = EpisodeResultV1.model_validate_json(
        (
            results_root / "run-1" / "cases" / "scripted_v1__fake_pick_place__s0" / "result.json"
        ).read_text(encoding="utf-8")
    )
    cmp_ok = compare_results(left, right, policy=ComparisonPolicy())
    assert cmp_ok.comparable is True
    assert cmp_ok.deltas["success_delta_right_minus_left"] == 1

    # Mismatched seed must be refused by ComparisonPolicy
    right_s1 = EpisodeResultV1.model_validate_json(
        (
            results_root / "run-1" / "cases" / "scripted_v1__fake_pick_place__s1" / "result.json"
        ).read_text(encoding="utf-8")
    )
    cmp_bad = compare_results(left, right_s1, policy=ComparisonPolicy())
    assert cmp_bad.comparable is False
    assert any("task/seed mismatch" in d for d in cmp_bad.discrepancies)

    # Export offline HTML trajectory report
    case_dir = results_root / "run-1" / "cases" / "scripted_v1__fake_pick_place__s0"
    html_path = export_trajectory_html(
        case_dir / "trace" / "events.jsonl",
        tmp_path / "traj-report",
        result_json=case_dir / "result.json",
    )
    assert html_path.is_file()
    content = html_path.read_text(encoding="utf-8")
    assert "BIGsmall-Harness Trajectory Inspector" in content
    assert "step_executed" in content
