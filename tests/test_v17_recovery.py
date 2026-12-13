"""No-network checks for the combined old/new C1 budget and adapter lease."""

import json
import sqlite3
from pathlib import Path

import pytest


@pytest.fixture
def driver(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import v17_resume_c1 as d

    monkeypatch.setattr(d, "R", tmp_path)
    return d


def test_carry_at_full_smoke_quota(driver, tmp_path):
    db = driver.ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    driver.enforce_carry(db)
    worst = sum(driver.matrix.quota(m) for m in driver.ep.METHODS) * driver.routing.MAX_REQUEST
    assert worst == 498_400_000
    prior = {"committed_nusd": 832_000, "charged_nusd": 0, "pending": 1}
    reservation = db.reserve(
        phase="smoke", run_id="probe", case_id="probe", counted_input_tokens=128, output_bound=32
    )
    with pytest.raises(driver.BudgetDenied):
        driver.boundary(db, worst, "smoke")
    db.settle(
        reservation,
        input_tokens=224,
        output_tokens=32,
        provider_request_id=None,
        provider_model=driver.routing.MODEL,
    )
    driver.boundary(db, worst, "smoke")
    with pytest.raises(driver.BudgetDenied):
        driver.boundary(db, worst + 1, "smoke")
    current = driver.summarize(db, prior)
    assert current["charged_nusd"] == 768_000
    assert current["committed_nusd"] == 1_600_000
    assert current["current_pending"] == 0 and current["prior_pending"] == 1
    with pytest.raises(driver.BudgetDenied):
        driver.smoke(db, prior)
    assert len(db.receipts()) == 1


@pytest.mark.parametrize("phase,cap", [("smoke", 500_000_000), ("formal", 9_500_000_000)])
def test_carry_persists_in_another_connection(driver, tmp_path, phase, cap):
    ledger = driver.ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    driver.enforce_carry(ledger)
    insert = """INSERT INTO requests (phase,run_id,case_id,counted_input_tokens,
                input_bound,output_bound,reserved_nusd) VALUES (?,'run','test',1,129,32,?)"""
    with sqlite3.connect(ledger.path) as c:
        c.execute(insert, (phase, cap - driver.PREVIOUS_HOLD))
        with pytest.raises(sqlite3.IntegrityError):
            c.execute(insert, (phase, 1))


def test_cohort_drift_prevents_dispatch(driver, tmp_path, monkeypatch):
    prior = tmp_path / "results/v17_robodojo"
    prior.mkdir(parents=True)
    (prior / "cost_ledger.json").write_text(json.dumps({"charged_nusd": 0}))
    with pytest.raises(driver.BudgetDenied):
        driver.check_prior(tmp_path)


def test_deployment_restored_on_exception(driver, tmp_path, monkeypatch):
    original = tmp_path / "new"
    checkout = tmp_path / "frozen"
    repo = tmp_path / "dojo"
    live = repo / "XPolicyLab/policy" / driver.ep.ADAPTER
    for folder, content in [
        (original / "integrations/robodojo/xpolicy_v17", "vla"),
        (checkout / "integrations/robodojo/xpolicy_v17", "c1"),
        (live, "vla"),
    ]:
        folder.mkdir(parents=True)
        (folder / "model.py").write_text(content)
    monkeypatch.setattr(driver.ep, "REPO", repo)
    monkeypatch.setattr(driver.ep, "ROOT", checkout)
    with pytest.raises(ValueError):
        with driver.deployment(original):
            assert (live / "model.py").read_text() == "c1"
            raise ValueError("fixture")
    assert (live / "model.py").read_text() == "vla"
    (live / "model.py").write_text("custom")
    with pytest.raises(RuntimeError):
        with driver.deployment(original):
            pytest.fail("must not alter custom adapter")
    assert (live / "model.py").read_text() == "custom"


def test_stage2_ratio_null_and_cost_sign(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import v17_stage2_results as stats

    cloud = dict(cloud_cost_nusd=100, cloud_calls=10, score=0, latency_ms=100, elapsed_s=250)
    router = dict(cloud_cost_nusd=45, cloud_calls=3, score=5, latency_ms=75, elapsed_s=300)
    values = stats.differences(dict(zip(stats.METHODS[1:], [cloud, router], strict=True)))
    assert values["retention"] is None
    assert values["call_reduction"] == 0.7
    assert values["cost_reduction"] == 0.55
    assert values["latency_reduction"] == 0.25
    assert values["elapsed_reduction"] == -0.2


def test_stage2_receipt_recalculation_detects_mismatch(driver, tmp_path):
    import v17_stage2_results as stats

    previous = dict(committed_nusd=832_000, charged_nusd=0, pending=1)
    db = driver.ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    x = db.reserve(
        phase="smoke", run_id="probe", case_id="probe", counted_input_tokens=128, output_bound=32
    )
    db.settle(
        x,
        input_tokens=9,
        output_tokens=5,
        provider_request_id=None,
        provider_model=driver.routing.MODEL,
    )
    driver.summarize(db, previous)
    _, record = stats.audit_ledger(tmp_path)
    assert record["charged_nusd"] == 68_000
    assert record["committed_nusd"] == 900_000
    with sqlite3.connect(db.path) as c:
        c.execute("UPDATE requests SET charged_nusd=0")
    with pytest.raises(ValueError, match="receipt export"):
        stats.audit_ledger(tmp_path)
    driver.summarize(db, previous)
    with pytest.raises(ValueError, match="tariff mismatch"):
        stats.audit_ledger(tmp_path)


def test_pause_cannot_clear_provider_failure(driver, tmp_path):
    (tmp_path / "preflight").mkdir()
    (tmp_path / "preflight/dispatch-paused.json").write_text(json.dumps({"current": "edge"}))
    (tmp_path / "preflight/paused-edge-check.json").write_text(
        json.dumps({"run_id": "edge", "cloud_calls": 0})
    )
    flag = tmp_path / "cloud_stop.json"
    flag.write_text(json.dumps({"error": "provider unavailable", "run": "test"}))
    with pytest.raises(driver.BudgetDenied):
        driver.check_pause()
    assert json.loads(flag.read_text())["error"] == "provider unavailable"


@pytest.mark.parametrize(
    "image,age,calls,ready",
    [(False, 1, 0, False), (True, 601, 0, False), (True, 1, 1, False), (True, 1, 0, True)],
)
def test_resume_requires_fresh_unbilled_visual_reply(driver, tmp_path, image, age, calls, ready):
    import time

    now = time.time()
    (tmp_path / "preflight").mkdir()
    marker = {
        "reason": "operator_pause_edge_507",
        "after_local_run": "edge",
        "timestamp": now - 900,
        "no_formal_cloud": True,
    }
    proof = dict(
        model="Qwen3.5-9B-MLX-4bit", validated_rgb=image, cloud_calls=calls, checked_at=now - age
    )
    (tmp_path / "preflight/edge-image-ready.json").write_text(json.dumps(proof))
    if ready:
        driver.check_ready(marker)
    else:
        with pytest.raises(driver.BudgetDenied):
            driver.check_ready(marker)


def test_next_group_stops_after_one_triplet(driver, tmp_path, monkeypatch):
    driver.ep.save(tmp_path / "smoke/gate.json", {"passed": True, "seeds": 4, "reserve_nusd": 1})
    driver.ep.save(tmp_path / "probe.json", {"http_status": 200})
    monkeypatch.setattr(driver, "available_seeds", lambda: {0, 1, 2})
    invoked = []
    monkeypatch.setattr(driver, "one_group", lambda *args: invoked.append(args[1:3]))
    monkeypatch.setattr(driver, "summarize", lambda *args: {"charged_nusd": 0})
    monkeypatch.setattr(driver.matrix, "tables", lambda: None)
    driver.formal(None, None, single_group=True)
    assert invoked == [(driver.ep.TASKS[0], 0)]


def test_free_interruption_requires_unmodified_trace_and_zero_charges(driver, tmp_path):
    import v17_stage2_results as stats

    method = driver.ep.METHODS[0]
    parent = tmp_path / "task/seed-1"
    attempt = parent / method / "run1"
    attempt.mkdir(parents=True)
    start = attempt / "start.json"
    journal = attempt / "routing_trace.jsonl"
    first = dict(
        method=method,
        run_id=attempt.name,
        phase="formal",
        task="task",
        seed=1,
        commit=driver.FROZEN,
        source_hash="source",
        config_hash="config",
    )
    driver.ep.save(start, first)
    journal.write_text(json.dumps(dict(route_tier="local", cloud_cost_nusd=0, cloud_calls=0)))
    frozen = dict(
        frozen_c1_commit=driver.FROZEN, source_hash="source", config_hashes={method: "config"}
    )
    driver.ep.save(
        attempt / "attempt.json",
        dict(
            **first,
            status="interrupted",
            official_result=None,
            cloud_calls=0,
            cloud_cost_nusd=0,
            local_requests=1,
            coordinator_exit=143,
            last_observed_frames=7,
            evidence_sha256={str(f): driver.ep.digest(f) for f in (start, journal)},
        ),
    )
    driver.ep.save(attempt / "original-reservation.json", dict(before=0, methods=driver.ep.METHODS))
    ledger = driver.ResponsesLedger(tmp_path / "ledger.sqlite3")
    driver.validate_continuation(parent, ledger)
    zero = stats.read_interruption(start, frozen, {})
    assert zero["score"] == 0 and zero["local_steps"] == 1 and not zero["matched"]
    assert "steps" not in zero and "elapsed_s" not in zero
    with pytest.raises(ValueError, match="interruption evidence"):
        stats.read_interruption(start, frozen, {"run1": [{}]})
    journal.write_text("changed")
    with pytest.raises(driver.BudgetDenied):
        driver.validate_continuation(parent, ledger)
    with pytest.raises(ValueError, match="interruption evidence"):
        stats.read_interruption(start, frozen, {})


def test_original_and_replacement_use_different_denominators(driver, tmp_path):
    import csv

    import v17_stage2_results as stats

    a = dict(
        method=driver.ep.METHODS[0],
        task="task",
        seed=1,
        phase="formal",
        score=0,
        success=0,
        error=1,
        matched=False,
        cloud_calls=0,
        cloud_cost_nusd=0,
        local_steps=6,
        local_failures=0,
        run_id="run1",
    )
    b = dict(a, run_id="run2", score=100, success=1, error=0, matched=True, local_steps=25)
    smoke = dict(b, phase="smoke", run_id="probe-run")
    rows = [b, smoke, a]
    scopes = {r["scope"]: r for r in stats.denominators(rows)}
    assert scopes["all_attempts"]["mean_score"] == 50
    assert scopes["first_attempt_per_cell"]["mean_score"] == 0
    assert scopes["completed_triplets"]["mean_score"] == 100
    assert scopes["all_attempts"]["local_steps"] == 31
    driver.matrix.csv_out(tmp_path / "formal-cells.csv", [dict(a, matched=True), b], ["run_id"])
    stats.reconcile_flags(tmp_path, rows)
    with (tmp_path / "formal-cells.csv").open() as f:
        assert [r["matched"] for r in csv.DictReader(f)] == ["False", "True"]
    with pytest.raises(ValueError, match="formal run ids"):
        stats.reconcile_flags(tmp_path, [b])


def test_missing_seed_prevents_new_dispatch(driver, tmp_path, monkeypatch):
    driver.ep.save(tmp_path / "smoke/gate.json", {"passed": True, "seeds": 4, "reserve_nusd": 1})
    driver.ep.save(tmp_path / "probe.json", {"http_status": 200})
    monkeypatch.setattr(driver.ep, "REPO", tmp_path)
    (tmp_path / "Assets/Eval_Layout/RoboDojo/arx_x5_16gb/1").mkdir(parents=True)
    assert driver.available_seeds() == {1}
    monkeypatch.setattr(driver, "one_group", lambda *args: pytest.fail("started missing seed"))
    driver.formal(None, None, single_group=True)


def test_zero_step_failure_must_identify_the_missing_seed(driver, tmp_path):
    import v17_stage2_results as stats

    method = driver.ep.METHODS[0]
    attempt = tmp_path / "run"
    attempt.mkdir()
    start = attempt / "start.json"
    first = dict(
        method=method,
        run_id=attempt.name,
        phase="formal",
        task="task",
        seed=3,
        commit=driver.FROZEN,
        source_hash="src",
        config_hash="cfg",
    )
    frozen = dict(frozen_c1_commit=driver.FROZEN, source_hash="src", config_hashes={method: "cfg"})
    driver.ep.save(start, first)
    driver.ep.save(
        attempt / "attempt.json",
        dict(
            **first,
            steps=0,
            episode=None,
            official_result=None,
            videos=[],
            telemetry=[],
            exit_code=0,
        ),
    )
    log = attempt / "eval.log"
    log.write_text("FileNotFoundError: '/Assets/Eval_Layout/RoboDojo/arx_x5_16gb/3'")
    row = stats.read_interruption(start, frozen, {})
    assert row["interruption"] == "missing_layout" and not row["matched"] and not row["vlm_calls"]
    log.write_text("FileNotFoundError: '/Assets/Eval_Layout/RoboDojo/arx_x5_16gb/30'")
    with pytest.raises(ValueError, match="missing layout evidence"):
        stats.read_interruption(start, frozen, {})
