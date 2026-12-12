import importlib.util
from pathlib import Path

import pytest


def test_paired_schedule_and_reuse():
    path = Path(__file__).parents[1] / "scripts/v16_robodojo_eval.py"
    spec = importlib.util.spec_from_file_location("v16_eval", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tier1 = mod.schedule("tier1")
    tier2 = mod.schedule("tier2")
    assert mod.schedule("precision") == [("insert_tubes", 0, "full"), ("insert_tubes", 1, "full")]
    assert len(tier1) == len(set(tier1)) == 12
    assert len(tier2) == len(set(tier2)) == 18
    assert len(set(tier1) & set(tier2)) == 6
    for task, seed, _ in tier2:
        assert {(task, seed, "raw"), (task, seed, "full")} <= set(tier2)
    with pytest.raises(ValueError):
        mod.official_episode({"details": {}})
    failure = {"layout_id": 0, "success": False, "score": 0.25}
    assert mod.official_episode({"eval_time": 1, "details": {"0": failure}}) == failure


def test_official_summary_only_uses_selected_results(tmp_path):
    import json

    path = Path(__file__).parents[1] / "scripts/v16_robodojo_eval.py"
    spec = importlib.util.spec_from_file_location("v16_eval", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    repo = tmp_path / "upstream"
    task = "stack_bowls"
    run = (
        repo
        / "eval_result/RoboDojo"
        / task
        / "bigsmall_harness/arx_x5_16gb"
        / "0_ckpt_name=full,action_type=ee"
        / "selected"
    )
    run.mkdir(parents=True)
    score = run / "_result.json"
    score.write_text("{}")
    (repo / "scripts").mkdir()
    official = repo / "scripts/robodojo.sh"
    official.write_text(
        'test "$1" = summarize && echo official > "$ROBODOJO_EVAL_ROOT/_summary.md"'
    )
    tier = tmp_path / "tier"
    mod.save(tier / task / "seed-0/full/record.json", {"official_result": str(score)})
    mod.official_summary(repo, tier, [(task, 0, "full")])
    output = tier / "official"
    assert (output / "_summary.md").read_text().strip() == "official"
    assert json.loads(next(output.rglob("selected")).joinpath("_result.json").read_text()) == {}


def test_cohort_and_smoke_gates(tmp_path, monkeypatch):
    import yaml

    path = Path(__file__).parents[1] / "scripts/v16_robodojo_eval.py"
    spec = importlib.util.spec_from_file_location("v16_eval", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hashes = mod.configurations()
    assert hashes["full"] != hashes["raw"]
    config = yaml.safe_load(mod.CONFIGS["full"].read_text())
    bad = tmp_path / "bad.yml"
    monkeypatch.setitem(mod.CONFIGS, "full", bad)
    for change in ({"model": "wrong"}, {"enable_gate": False}, {"extra": True}, {"enable_gate": 1}):
        bad.write_text(yaml.safe_dump({**config, **change}))
        with pytest.raises(ValueError):
            mod.configurations()
    frozen = dict(source_hash="sha", config_hashes=hashes, commit="git")
    cell = ("example", 0, "full")
    record = dict(
        task="example",
        seed=0,
        method="full",
        model=mod.MODEL,
        enable_thinking=False,
        source_hash="sha",
        config_hash=hashes["full"],
        commit="git",
    )
    for key, value in (
        ("model", "other"),
        ("source_hash", "other"),
        ("config_hash", hashes["raw"]),
        ("seed", 1),
        ("method", "raw"),
        ("enable_thinking", True),
    ):
        with pytest.raises(ValueError, match="identity"):
            mod.verify_record(dict(record, **{key: value}), cell, frozen)
    record = dict(exit_code=0, episode={}, elapsed_s=10)
    trace = dict(
        status="ended",
        vlm_calls=1,
        images_sent_count=3,
        transport_errors=0,
        parse_errors=0,
        cloud_cost_usd=0,
        inferences=[{"latency_ms": 6500}],
    )
    mod.smoke_gate(record, trace)
    for change in (
        {"transport_errors": 1},
        {"parse_errors": 1},
        {"images_sent_count": 0},
        {"cloud_cost_usd": 1},
        {"inferences": [{"latency_ms": 6500.1}]},
    ):
        with pytest.raises(RuntimeError):
            mod.smoke_gate(record, {**trace, **change})


def test_smoke_freeze_requires_exact_staged_tree_and_identity(monkeypatch):
    path = Path(__file__).parents[1] / "scripts/v16_robodojo_eval.py"
    spec = importlib.util.spec_from_file_location("v16_eval", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    candidate = dict(tree="tested", commit="parent", source_hash="src", config_hashes={})
    frozen = dict(candidate, commit="new")
    monkeypatch.setattr(mod.subprocess, "check_output", lambda *a, **kw: "tested parent\n")
    mod.verify_smoke_cohort(candidate, frozen)
    mod.verify_smoke_cohort(frozen, frozen)
    for change in (
        {"tree": "changed"},
        {"source_hash": "changed"},
        {"commit": "unrelated"},
        {"config_hashes": {"x": "changed"}},
    ):
        with pytest.raises(RuntimeError, match="cohort"):
            mod.verify_smoke_cohort({**candidate, **change}, frozen)
    with pytest.raises(RuntimeError, match="cohort"):
        mod.verify_smoke_cohort(dict(candidate, tree="other"), dict(frozen, tree="other"))
