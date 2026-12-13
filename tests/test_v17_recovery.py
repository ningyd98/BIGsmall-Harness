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
