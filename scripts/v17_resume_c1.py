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
import time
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


def check_pause():
    marker = ep.read_json(R / "cloud_stop.json")
    paused = ep.read_json(R / "preflight/dispatch-paused.json")
    check = ep.read_json(R / "preflight/paused-edge-check.json")
    if (
        set(marker) != {"reason", "after_local_run", "no_formal_cloud", "timestamp"}
        or marker["reason"] != "operator_pause_edge_507"
        or marker["no_formal_cloud"] is not True
        or marker["after_local_run"] != paused["current"]
        or paused["current"] != check["run_id"]
        or check["cloud_calls"] != 0
    ):
        raise BudgetDenied("only the recorded operator pause is resumable")
    return marker


def check_ready(marker):
    proof = ep.read_json(R / "preflight/edge-image-ready.json")
    if (
        proof.get("model") != "Qwen3.5-9B-MLX-4bit"
        or proof.get("validated_rgb") is not True
        or proof.get("cloud_calls") != 0
        or not marker["timestamp"] < proof["checked_at"] <= time.time()
        or time.time() - proof["checked_at"] > 600
    ):
        raise BudgetDenied("fresh Mac RGB validation required")


def resume_first_group(ledger):
    """Resume only a completed free cell, with the original reservation and no paid retry."""
    verify_sources()
    stop = check_pause()
    check_ready(stop)
    gate = ep.read_json(R / "smoke/gate.json")
    schedule = ep.read_json(R / "formal/schedule.json")
    if (
        not gate["passed"]
        or ep.read_json(R / "probe.json")["http_status"] != 200
        or schedule != [[t, s] for s in range(gate["seeds"]) for t in ep.TASKS]
        or any(row["phase"] == "formal" for row in ledger.receipts())
    ):
        raise BudgetDenied("calendar, payment or gate drift")
    task, seed = schedule[0]
    group = R / "formal" / task / f"seed-{seed}"
    first, *remaining = ep.METHODS
    local = ep.read_json(group / first / "record.json")
    hold = ep.read_json(group / "reservation.json")
    worst = sum(matrix.quota(m) for m in ep.METHODS) * routing.MAX_REQUEST
    current = routing.export(ledger)
    meta = ep.read_json(R / "frozen_c1.json")
    if (
        local["run_id"] != stop["after_local_run"]
        or local["method"] != first
        or (local["task"], local["seed"]) != (task, seed)
        or local["phase"] != "formal"
        or local["commit"] != FROZEN
        or local["source_hash"] != meta["source_hash"]
        or local["config_hash"] != meta["config_hashes"][first]
        or local["cloud_calls"]
        or hold["before"] != current["committed_nusd"]
        or hold["reserved_nusd"] != max(worst, gate["reserve_nusd"])
        or hold["methods"] != list(ep.METHODS)
        or len(list((R / "formal").rglob("start.json"))) != 1
        or any(ep.digest(Path(p)) != sha for p, sha in local["evidence_sha256"].items())
    ):
        raise BudgetDenied("inconsistent prior cell")
    matrix.validate(local, ledger)
    boundary(ledger, hold["reserved_nusd"], "formal")
    history = R / "preflight/paused-group"
    history.mkdir(parents=True, exist_ok=False)
    for filename in ("denominator.json", "formal-cells.csv", "paired-deltas.csv"):
        shutil.copy2(R / "validation" / filename, history / filename)
    for src in (R / "formal/interruption.json", R / "cloud_stop.json"):
        os.replace(src, history / src.name)
    records = [local]
    for method in remaining:
        boundary(ledger, matrix.quota(method) * routing.MAX_REQUEST, "formal")
        record = ep.execute(group / method, task, seed, method, "formal")
        matrix.validate(record, ledger)
        records.append(record)
        if (R / "cloud_stop.json").exists():
            raise BudgetDenied("provider failure")
    matched = ep.compare_initial_views(records)
    if not matched["scene_consistent"]:
        ep.save(group / "mismatch.json", matched)
        raise RuntimeError("scene mismatch")
    ep.save(
        group / "matched.json",
        dict(task=task, seed=seed, runs=[r["run_id"] for r in records], **matched),
    )
    matrix.tables()


def validate_continuation(folder, ledger):
    """Only retry a fully documented, unbilled interruption before any cloud cell."""
    starts = list(folder.glob("*/*/start.json"))
    if not starts:
        return
    if len(starts) != 1 or list(folder.glob("*/record.json")):
        raise BudgetDenied("review existing attempts")
    attempt = starts[0].parent
    record = ep.read_json(attempt / "attempt.json")
    first = ep.read_json(starts[0])
    hold = ep.read_json(attempt / "original-reservation.json")
    if (
        record.get("status") != "interrupted"
        or record["run_id"] != first["run_id"]
        or record["run_id"] != attempt.name
        or record["commit"] != FROZEN
        or record["method"] != ep.METHODS[0]
        or record["phase"] != "formal"
        or record["cloud_calls"] != 0
        or record["cloud_cost_nusd"] != 0
        or record.get("official_result") is not None
        or not record.get("evidence_sha256")
        or any(ep.digest(Path(p)) != sha for p, sha in record["evidence_sha256"].items())
        or any(row["run_id"] == record["run_id"] for row in ledger.receipts())
        or hold["before"] != routing.export(ledger)["committed_nusd"]
        or hold["methods"] != list(ep.METHODS)
    ):
        raise BudgetDenied("unverified interruption")


def available_seeds():
    """Only inspect the public seed directory names, never the scene files."""
    parent = ep.REPO / "Assets/Eval_Layout/RoboDojo/arx_x5_16gb"
    return {int(p.name) for p in parent.iterdir() if p.name.isdecimal() and p.is_dir()}


def formal(ledger, previous, *, single_group=False):
    gate = ep.read_json(R / "smoke/gate.json")
    if (
        not gate["passed"]
        or (R / "cloud_stop.json").exists()
        or ep.read_json(R / "probe.json")["http_status"] != 200
    ):
        raise BudgetDenied("not qualified")
    schedule = [(t, s) for s in range(gate["seeds"]) for t in ep.TASKS]
    ep.save(R / "formal/schedule.json", schedule)
    public = available_seeds()
    for task, seed in schedule:
        marker = R / "formal" / task / f"seed-{seed}" / "matched.json"
        if marker.exists():
            for m in ep.METHODS:
                matrix.validate(ep.read_json(marker.parent / m / "record.json"), ledger)
            continue
        if seed not in public:
            print("unavailable public seed", seed, flush=True)
            return
        if single_group:
            validate_continuation(marker.parent, ledger)
        one_group("formal", task, seed, ledger, gate["reserve_nusd"])
        summary = summarize(ledger, previous)
        matrix.tables()
        print("completed", task, seed, summary["charged_nusd"], flush=True)
        if single_group:
            return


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
            if not routing.authorized() or (
                phase != "resume-local" and (R / "cloud_stop.json").exists()
            ):
                raise BudgetDenied("not authorized")
            if phase == "resume-local":
                check_ready(check_pause())
            ledger = ResponsesLedger(R / "cloud_budget.sqlite3")
            enforce_carry(ledger)
            try:
                if phase == "smoke":
                    smoke(ledger, previous)
                else:
                    if phase == "resume-local":
                        resume_first_group(ledger)
                        summarize(ledger, previous)
                    formal(ledger, previous, single_group=phase == "next-group")
            except Exception as exc:
                ep.save(R / phase / "interruption.json", dict(error=type(exc).__name__))
                raise
            finally:
                summarize(ledger, previous)
                matrix.tables()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["verify", "smoke", "formal", "resume-local", "next-group"]
    )
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    try:
        run(args.phase, args.original)
    except Exception as error:
        print("stopped", type(error).__name__, flush=True)
        raise SystemExit(1) from None
