from __future__ import annotations

import json
from pathlib import Path

import pytest

from bigsmall_harness.cli import main as cli_main
from bigsmall_harness.devtools import default_repo_root, run_leak_audit


def test_zero_ground_truth_leak_audit_passes() -> None:
    report = run_leak_audit(default_repo_root())
    assert report.files_scanned >= 10
    assert report.ok is True, f"unexpected leak findings: {report.findings}"


def test_cli_end_to_end_including_rerun_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["env", "doctor", "--skip-probes"]) == 0
    assert json.loads(capsys.readouterr().out)["safety_boundary_ok"] is True

    assert cli_main(["bench", "list"]) == 0
    names = {b["name"] for b in json.loads(capsys.readouterr().out)["benchmarks"]}
    assert {
        "fake_manipulation",
        "libero",
        "bigsmall_franka",
        "ros2_moveit_dry_run",
        "isaac_franka",
    } <= names

    results_root = tmp_path / "runs"
    assert (
        cli_main(
            [
                "bench",
                "eval",
                "--benchmark",
                "fake_manipulation",
                "--results-root",
                str(results_root),
                "--run-id",
                "r1",
                "--agent-config",
                "configs/agents/scripted_full.yaml",
                "--task",
                "fake_pick_place",
                "--seed",
                "0",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["succeeded_cases"] == 1

    case_dir = results_root / "r1" / "cases" / "scripted_full_v1__fake_pick_place__s0"
    rrd_out = tmp_path / "trace.rrd"
    assert (
        cli_main(
            [
                "bench",
                "rerun",
                "--events",
                str(case_dir / "trace" / "events.jsonl"),
                "--result-json",
                str(case_dir / "result.json"),
                "--output",
                str(rrd_out),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert rrd_out.is_file() and rrd_out.stat().st_size > 0

    assert cli_main(["dev", "leak-audit"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert cli_main(["safety", "verify-shield"]) == 0
    assert json.loads(capsys.readouterr().out)["hardware_execution_gate"] == "LOCKED"
