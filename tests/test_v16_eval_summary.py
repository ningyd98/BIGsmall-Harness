import csv
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def summary():
    path = Path(__file__).parents[1] / "scripts/v16_robodojo_summary.py"
    spec = importlib.util.spec_from_file_location("v16_summary", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_same_layout_required_for_ablation(summary):
    raw = {"task": "t", "seed": 0, "layout": 0, "instruction_sha256": "abc", "score": 75}
    raw.update(model="Qwen3.5-9B-MLX-4bit", enable_thinking=False, source_hash="abc")
    for key, value in (("model", "other"), ("enable_thinking", True), ("source_hash", "other")):
        with pytest.raises(ValueError, match=key):
            summary.pair_difference(raw, dict(raw, **{key: value}))
    with pytest.raises(ValueError, match="layout"):
        summary.pair_difference(raw, dict(raw, layout=1))
    with pytest.raises(ValueError, match="instruction"):
        summary.pair_difference(raw, dict(raw, instruction_sha256="def"))
    assert summary.pair_difference(raw, dict(raw, score=50))["score"] == -25
    assert summary.pair_difference(raw, raw)["ik_rejects"] is None


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_record(directory, task, seed, method):
    run = directory / task / f"seed-{seed}" / method
    evidence = run / "run"
    n = seed + 1
    calls = [
        {
            "error": None,
            "latency_ms": 1000 * n,
            "completion_tokens": 20,
            "prompt_tokens": 100,
            "decision": {"primitive": "WAIT", "prior_outcome": "uncertain"},
        }
        for _ in range(n)
    ]
    if method == "raw":
        calls.append(
            {
                "error": "transport",
                "prompt_tokens": None,
                "completion_tokens": None,
                "latency_ms": 60000,
            }
        )
    else:
        calls[-1]["decision"]["prior_outcome"] = "failed"
        calls[-1]["previous_effect_verified"] = False
    trace = {
        "model": "Qwen3.5-9B-MLX-4bit",
        "enable_thinking": False,
        "inferences": calls,
        "vlm_calls": len(calls),
        "instruction_sha256": f"{task}-{seed}",
        "images_sent_count": 3 * n,
        "parse_errors": 0,
        "inference_errors": int(method == "raw"),
        "safety_blocks": 0,
        "safety_clips": int(method == "full"),
        "verified_subgoals": int(method == "full"),
        "g3_interventions": 0,
        "g4_recoveries": int(method == "full"),
        "completed_resubmissions": 1,
        "duplicate_dispatches": int(method == "raw"),
        "manipulation_dispatches": n,
        "middleware_holds": int(method == "full"),
        "g4_duplicate_blocks": int(method == "full"),
        "tracking_stalls": 1,
        "cloud_cost_usd": 0.0,
        "blocks": [{"kind": "DONE", "first_frame": 39, "waypoint_position_error_m": 0.025}],
    }
    file = evidence / "episode.json"
    dump(file, trace)
    dump(evidence / "client_ik.json", {"ik_calls": 160, "ik_rejections": 5})
    record = {
        "task": task,
        "seed": seed,
        "method": method,
        "dimension": "d",
        "source_hash": "abc",
        "run_id": f"{task}{seed}{method}",
        "steps": 80,
        "elapsed_s": 100,
        "gpu_peak_used_mib": 1400,
        "telemetry": [str(file)],
        "telemetry_dir": str(evidence),
        "official_result": str(run / "_result.json"),
        "episode": {
            "layout_id": 100 + seed,
            "score": 0.25 if method == "raw" else 0.5,
            "success": False,
        },
        "reused_from": "previous-record.json" if seed < 2 and method == "full" else None,
    }
    dump(run / "record.json", record)
    return record


def test_paired_summary_full_denominators_and_pooled_rates(tmp_path, summary):
    schedule = [(t, s, m) for t in ("a", "b", "c") for s in range(3) for m in ("raw", "full")]
    dump(tmp_path / "schedule.json", schedule)
    for t, s, m in schedule:
        write_record(tmp_path, t, s, m)
    summary.summarize(tmp_path, paired=True)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["scheduled"] == report["scored"] == 18
    assert (
        report["paired_overall"]["scheduled_pairs"]
        == report["paired_overall"]["matched_pairs"]
        == 9
    )
    assert report["paired_overall"]["mean_delta_full_minus_raw"]["score"] == 25.0
    # Per-task 1+2+3 responses cost 1*1 + 2*2 + 3*3 seconds end-to-end.
    by_method = {d["method"]: d for d in report["per_method"]}
    raw, full = by_method["raw"], by_method["full"]
    assert raw["totals"]["vlm_calls"] == 27
    assert raw["totals"]["vlm_responses"] == 18
    assert raw["totals"]["completion_tokens"] == 360
    assert raw["totals"]["response_latency_sum_ms"] == 42000
    assert raw["pooled"]["completion_tokens_per_s"] == pytest.approx(360 / 42)
    assert raw["pooled"]["latency_ms"] == pytest.approx(42000 / 18)
    assert raw["means"]["latency_ms"] == 2000
    assert full["totals"]["verified_subgoals"] == full["totals"]["safety_clips"] == 9
    assert full["totals"]["manipulation_proposals"] == 27
    assert full["pooled"]["completed_resubmission_rate"] == 0
    assert full["pooled"]["repeated_proposal_rate"] == pytest.approx(9 / 27)
    assert raw["pooled"]["completed_resubmission_rate"] == 0.5
    assert full["failure_signal_episodes"]["vlm_reported_failure"] == 9
    assert raw["failure_signal_episodes"]["model_request_failure"] == 9
    assert len(report["failure_evidence"]) == 18
    assert all(
        row["ik_rejects"] == 5 and row["first_done_frame"] == 39
        for row in report["failure_evidence"]
    )
    with (tmp_path / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 and rows[0]["duplicate_dispatches"] == "1"
    assert rows[0]["telemetry"].endswith("episode.json")
    assert sum(bool(r["reused_from"]) for r in rows) == 6


def test_missing_cells_telemetry_or_token_usage_stays_null(tmp_path, summary):
    schedule = [("t", 0, "raw"), ("t", 0, "full"), ("t", 1, "raw"), ("t", 1, "full")]
    dump(tmp_path / "schedule.json", schedule)
    raw = write_record(tmp_path, "t", 0, "raw")
    full = write_record(tmp_path, "t", 0, "full")
    trace_file = Path(raw["telemetry"][0])
    trace = json.loads(trace_file.read_text())
    trace["inferences"][0]["completion_tokens"] = None
    trace["completion_tokens"] = 0
    dump(trace_file, trace)
    missing = write_record(tmp_path, "t", 1, "full")
    Path(missing["telemetry"][0]).unlink()
    Path(full["telemetry_dir"], "client_ik.json").unlink()
    summary.summarize(tmp_path, paired=True)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["scheduled"] == 4 and report["scored"] == 3
    assert report["paired_overall"]["matched_pairs"] == 1
    assert report["paired_overall"]["mean_delta_full_minus_raw"]["score"] is None
    assert report["paired_overall"]["measured_pairs_by_metric"]["score"] == 1
    assert report["paired_differences"][0]["delta_full_minus_raw"]["ik_rejects"] is None
    assert (
        report["paired_differences"][0]["delta_full_minus_raw"]["completion_tokens_per_s"] is None
    )
    assert summary.flatten(raw)["responses_with_completion_usage"] == 0
    assert summary.flatten(raw)["prompt_tokens"] == 100
    assert summary.flatten(missing)["safety_clips"] is None
    assert summary.flatten(missing)["latency_ms"] is None
    assert report["pooled"]["completion_tokens_per_s"] is None
    assert report["failure_signal_episodes"]["unscored"] == 1


def test_zero_dispatches_are_not_zero_duplicate_rate(summary):
    assert (
        summary.rates({"manipulation_dispatches": 0, "duplicate_dispatches": 0})[
            "completed_resubmission_rate"
        ]
        is None
    )
    assert summary.inference_usage({"vlm_calls": 0, "inferences": []})["completion_tokens"] == 0
    assert summary.inference_usage({"vlm_calls": 3, "inferences": []}) == {}


def test_archive_isolation_and_freeze(tmp_path, summary):
    archive = tmp_path / "archive"
    dump(archive / "inventory.json", {"old_root": str(tmp_path)})
    source = tmp_path / "smoke"
    record = write_record(source, "t", 0, "full")
    source.rename(archive / "smoke")
    dump(Path(record["telemetry"][0]), {"model": "wrong cohort"})
    path = archive / "smoke/t/seed-0/full/record.json"
    row = summary.flatten(summary.archived_record(path, archive))
    assert row["model"] == "Qwen3.5-9B-MLX-4bit"
    assert summary.load(path) == record
    (tmp_path / "video.mp4").write_bytes(b"test")
    (tmp_path / "scores.csv").write_text("score")
    summary.freeze(tmp_path)
    stored = summary.load(tmp_path / "FREEZE.sha256.json")
    assert stored == summary.inventory(tmp_path)
    assert "scores.csv" in stored and "video.mp4" not in stored
    assert "FREEZE.sha256.json" not in stored
    (tmp_path / "scores.csv").write_text("changed")
    assert stored != summary.inventory(tmp_path)
