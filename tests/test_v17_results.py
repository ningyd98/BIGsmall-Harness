"""Keep aborted attempts in the denominator even if the same cell is rerun."""

import csv
import json
from pathlib import Path


def test_interrupted_run_cannot_inherit_replacement_match(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import v17_vla_pairs as pairs

    monkeypatch.setattr(pairs, "BASE", tmp_path)
    group = tmp_path / "paired/example/seed-1"
    run = group / "Hybrid_VLA_BIGsmall/aborted"
    run.mkdir(parents=True)
    metadata = dict(task="example", seed=1, method="Hybrid_VLA_BIGsmall", run_id="aborted")
    (run / "start.json").write_text(json.dumps(metadata))
    (run.parent / "record.json").write_text(json.dumps({"run_id": "rerun"}))
    (group / "matched.json").write_text(json.dumps({"runs": ["baseline", "rerun"]}))
    pairs.export_cells()
    with (tmp_path / "paired-vla-results.csv").open() as f:
        (row,) = list(csv.DictReader(f))
    assert (row["run_id"], row["matched"], row["error"]) == ("aborted", "False", "True")
    assert (row["score"], row["success"], row["cloud_cost_nusd"]) == ("0", "0", "0")


def test_summary_includes_interruptions_without_imputing_latency(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from v17_results import method_totals

    aborted = dict(method="hybrid", score="0", success="0", error="True")
    ok = dict(
        method="hybrid",
        score="100",
        success="1",
        error="False",
        vla_calls="2",
        vla_ms="240",
        gpu_peak_used_mib="11111",
    )
    second = dict(ok, vla_calls="1", vla_ms="510")
    (total,) = method_totals([aborted, ok, second], "all_attempts")
    assert total["episodes"] == 3 and total["telemetry_episodes"] == 2
    assert total["mean_score"] == 200 / 3 and total["sr"] == 2 / 3
    assert total["mean_vla_ms"] == 330 and total["errors"] == 1
    (missing,) = method_totals([aborted], "first_attempt_per_cell")
    assert missing["mean_score"] == 0 and missing["mean_vla_ms"] is None
    assert missing["peak_mib"] is None
