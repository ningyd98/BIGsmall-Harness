"""Continue the frozen C1 cohort from a separate 4670139 checkout.

Run with the frozen checkout as CWD, using its src and scripts on PYTHONPATH
and python -P. The prior 401 reserve remains in the original read-only ledger.
"""

import argparse
import fcntl
import os
import shutil
import sqlite3
import subprocess
from contextlib import contextmanager
from pathlib import Path

import httpx
import v17_episode as ep
import v17_matrix as matrix

from bigsmall_harness.evaluation.responses_ledger import (
    HARD_CAP_NUSD,
    SMOKE_CAP_NUSD,
    SOFT_CAP_NUSD,
    BudgetDenied,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.integrations.robodojo import routing

FROZEN = "4670139c69653eba6ade01cc67c9fd047f2f6264"
PREVIOUS_HASH = "56281df44795bdefbf02deb43216f84fe748199b76e8052a74f0084ff21293fb"
PREVIOUS_DB = "11bfad54a59cdffa9f1fcab0e6964c8ac4cb879e2f39f99acc323b4474071ddb"
PREVIOUS_HOLD = 832000
R = ep.RESULTS
TASK = "stack_bowls"


def check_prior(original):
    prior = original / "results/v17_robodojo"
    doc = prior / "cost_ledger.json"
    db = prior / "cloud_budget.sqlite3"
    if (
        ep.digest(doc) != PREVIOUS_HASH
        or ep.digest(db) != PREVIOUS_DB
        or ep.read_json(prior / "probe.json") != {"http_status": 401}
    ):
        raise BudgetDenied("unexpected prior ledger")
    export = ep.read_json(doc)
    if (export["pending"], export["charged_nusd"], export["committed_nusd"]) != (
        1,
        0,
        PREVIOUS_HOLD,
    ):
        raise BudgetDenied("unrecognized prior hold")
    return export


def boundary(ledger, amount, phase):
    # Count the prior, unconfirmed 401 at its full reserved value.
    routing.precheck(ledger, amount + PREVIOUS_HOLD, phase)


def enforce_carry(ledger):
    # The policy opens a separate connection in the simulator process. Enforce
    # the same carry-in in SQLite, including any pending or deferred requests.
    with sqlite3.connect(ledger.path) as db:
        db.execute(f"""
            CREATE TRIGGER IF NOT EXISTS prior_v17_smoke_hold
            BEFORE INSERT ON requests
            WHEN (
              NEW.reserved_nusd + {PREVIOUS_HOLD} + COALESCE((
                SELECT SUM(COALESCE(charged_nusd,deferred_hold_nusd,reserved_nusd))
                FROM requests LEFT JOIN deferred_formal_charges USING(request_no)
              ),0) > {min(HARD_CAP_NUSD, SOFT_CAP_NUSD)}
              OR (NEW.phase='smoke' AND
                NEW.reserved_nusd + {PREVIOUS_HOLD} + COALESCE((
                  SELECT SUM(COALESCE(charged_nusd,reserved_nusd))
                  FROM requests WHERE phase='smoke'
                ),0) > {SMOKE_CAP_NUSD})
            )
            BEGIN SELECT RAISE(ABORT, 'cumulative budget exceeded'); END;
        """)


def summarize(ledger, previous):
    data = routing.export(ledger)
    smoke = sum(
        (r["charged_nusd"] if r["charged_nusd"] is not None else r["reserved_nusd"])
        for r in data["receipts"]
        if r["phase"] == "smoke"
    )
    combined = dict(
        prior_ledger_sha256=PREVIOUS_HASH,
        prior_probe_http_status=401,
        prior_hold_nusd=previous["committed_nusd"],
        prior_pending=previous["pending"],
        current_pending=data["pending"],
        current_ledger_sha256=ep.digest(R / "cost_ledger.json"),
        charged_nusd=previous["charged_nusd"] + data["charged_nusd"],
        committed_nusd=previous["committed_nusd"] + data["committed_nusd"],
        smoke_committed_nusd=previous["committed_nusd"] + smoke,
        soft_cap_nusd=SOFT_CAP_NUSD,
        hard_cap_nusd=HARD_CAP_NUSD,
        smoke_cap_nusd=SMOKE_CAP_NUSD,
    )
    ep.save(R / "cumulative_cost.json", combined)
    if (
        combined["committed_nusd"] > min(SOFT_CAP_NUSD, HARD_CAP_NUSD)
        or combined["smoke_committed_nusd"] > SMOKE_CAP_NUSD
    ):
        raise BudgetDenied("reconciliation required")
    return combined


def tree(p):
    return {
        str(f.relative_to(p)): ep.digest(f)
        for f in p.rglob("*")
        if f.suffix in {".py", ".sh", ".yaml", ".yml"}
    }


def replace(source, target):
    tmp = target.with_suffix(".v17-swap")
    if tmp.exists():
        raise RuntimeError("unexpected deployment temp file")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)


@contextmanager
def deployment(original):
    old = original / "integrations/robodojo/xpolicy_v17"
    live = ep.REPO / "XPolicyLab/policy" / ep.ADAPTER
    frozen = ep.ROOT / "integrations/robodojo/xpolicy_v17"
    old_files, frozen_files = tree(old), tree(frozen)
    if (
        live.is_symlink()
        or (live / "model.py").is_symlink()
        or tree(live) != old_files
        or set(old_files) != set(frozen_files)
        or [x for x in old_files if old_files[x] != frozen_files[x]] != ["model.py"]
    ):
        raise RuntimeError("unexpected deployment drift")
    replace(frozen / "model.py", live / "model.py")
    try:
        yield
    finally:
        if tree(live) != frozen_files or tree(old) != old_files:
            raise RuntimeError("deployment changed externally")
        replace(old / "model.py", live / "model.py")
        if tree(live) != old_files:
            raise RuntimeError("restoration failed")
        print("v1.7 deployment restored", flush=True)


def verify_sources():
    meta = ep.read_json(R / "frozen_c1.json")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=ep.ROOT, text=True
        ).strip()

    if (
        ep.ROOT != Path.cwd()
        or git("rev-parse", "HEAD") != FROZEN
        or meta["frozen_c1_commit"] != FROZEN
        or git("rev-parse", "HEAD^{tree}") != meta["git_tree"]
        or git("status", "--porcelain")
        or not Path(routing.__file__).resolve().is_relative_to(ep.ROOT)
        or not Path(matrix.__file__).resolve().is_relative_to(ep.ROOT)
        or meta["source_hash"] != ep.fingerprint()
        or meta["config_hashes"] != {m: ep.digest(p) for m, p in ep.CONFIGS.items()}
    ):
        raise RuntimeError("frozen cohort mismatch")
    print("source and configuration match", FROZEN, flush=True)


def one_group(phase, task, seed, ledger, calibrated):
    verify_sources()
    worst = sum(matrix.quota(m) for m in ep.METHODS) * routing.MAX_REQUEST
    boundary(ledger, max(worst, calibrated), phase)
    return matrix.group(task, seed, phase, ledger, calibrated)


def smoke(ledger, previous):
    if ledger.receipts() or (R / "probe.json").exists():
        raise BudgetDenied("never repeat probe")
    boundary(ledger, token_cost_nusd(256, 32), "smoke")
    with httpx.Client(timeout=60, follow_redirects=False, trust_env=False) as client:
        status = routing.probe(ledger, client)
    ep.save(R / "probe.json", dict(http_status=status))
    totals = summarize(ledger, previous)
    print("probe", status, totals["charged_nusd"], totals["committed_nusd"], flush=True)
    if status != 200:
        return
    records = one_group("smoke", TASK, 0, ledger, 0)
    totals = summarize(ledger, previous)
    passed = matrix.smoke_gate(records, totals["smoke_committed_nusd"])
    cost = sum(r["cloud_cost_nusd"] for r in records)
    seeds, reserve = matrix.size_matrix(cost, totals["committed_nusd"]) if passed else (0, 0)
    ep.save(
        R / "smoke/gate.json",
        dict(
            passed=passed,
            unit_pair_cost_nusd=cost,
            smoke_nusd=totals["charged_nusd"],
            smoke_committed_nusd=totals["smoke_committed_nusd"],
            seeds=seeds,
            reserve_nusd=reserve,
            results=[matrix.metrics(r) for r in records],
        ),
    )
    print("gate", passed, "seeds", seeds, flush=True)


def formal(ledger, previous):
    gate = ep.read_json(R / "smoke/gate.json")
    if (
        not gate["passed"]
        or (R / "cloud_stop.json").exists()
        or ep.read_json(R / "probe.json")["http_status"] != 200
    ):
        raise BudgetDenied("not qualified")
    schedule = [(t, s) for s in range(gate["seeds"]) for t in ep.TASKS]
    ep.save(R / "formal/schedule.json", schedule)
    for task, seed in schedule:
        marker = R / "formal" / task / f"seed-{seed}" / "matched.json"
        if marker.exists():
            for m in ep.METHODS:
                matrix.validate(ep.read_json(marker.parent / m / "record.json"), ledger)
            continue
        one_group("formal", task, seed, ledger, gate["reserve_nusd"])
        summary = summarize(ledger, previous)
        matrix.tables()
        print("completed", task, seed, summary["charged_nusd"], flush=True)


def run(phase, original):
    if original.resolve() == ep.ROOT:
        raise RuntimeError("separate frozen checkout required")
    with (
        (R / "matrix.lock").open("a") as mutex,
        (original / "results/v17_robodojo/matrix.lock").open("rb") as other,
    ):
        for lock in (other, mutex):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = check_prior(original)
        with deployment(original):
            verify_sources()
            if phase == "verify":
                return
            if not routing.authorized() or (R / "cloud_stop.json").exists():
                raise BudgetDenied("not authorized")
            ledger = ResponsesLedger(R / "cloud_budget.sqlite3")
            enforce_carry(ledger)
            try:
                if phase == "smoke":
                    smoke(ledger, previous)
                else:
                    formal(ledger, previous)
            except Exception as exc:
                ep.save(R / phase / "interruption.json", dict(error=type(exc).__name__))
                raise
            finally:
                summarize(ledger, previous)
                matrix.tables()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["verify", "smoke", "formal"])
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    try:
        run(args.phase, args.original)
    except Exception as error:
        print("stopped", type(error).__name__, flush=True)
        raise SystemExit(1) from None
