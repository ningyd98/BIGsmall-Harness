"""One paid launch, interlocked smoke qualification, complete group reservations."""

import argparse
import csv
import fcntl
from pathlib import Path

import httpx
import yaml
from v17_episode import (
    CONFIGS,
    METHODS,
    RESULTS,
    TASKS,
    compare_initial_views,
    execute,
    fingerprint,
    read_json,
    save,
)

from bigsmall_harness.evaluation.responses_ledger import (
    SMOKE_CAP_NUSD,
    SOFT_CAP_NUSD,
    BudgetDenied,
    ResponsesLedger,
)
from bigsmall_harness.integrations.robodojo.routing import (
    MAX_REQUEST,
    Options,
    authorized,
    export,
    precheck,
    probe,
)


def size_matrix(cost, committed):
    if cost <= 0:
        raise BudgetDenied("no calibrated paid observations")
    reserve = (cost * 120 + 99) // 100
    affordable = [n for n in (3, 2, 1) if committed + n * len(TASKS) * reserve <= SOFT_CAP_NUSD]
    if committed + 4 * len(TASKS) * reserve <= SOFT_CAP_NUSD:
        return 4, reserve
    return (affordable[0] if affordable else 0), reserve


def quota(m):
    return Options.model_validate(
        yaml.safe_load(CONFIGS[m].read_text())
    ).max_cloud_calls_per_episode


def metrics(record):
    t = read_json(Path(record["telemetry"][0]))
    values = {
        k: record[k]
        for k in (
            "task",
            "seed",
            "method",
            "phase",
            "run_id",
            "layout_hash",
            "steps",
            "cloud_cost_nusd",
            "cloud_calls",
            "vlm_calls",
            "prompt_tokens",
            "completion_tokens",
            "g3_interventions",
            "g4_recoveries",
            "g4_duplicate_blocks",
            "verified_subgoals",
            "safety_blocks",
            "safety_clips",
            "ik_calls",
            "ik_rejections",
            "ik_rate",
            "parse_errors",
            "transport_errors",
            "elapsed_s",
            "gpu_peak_used_mib",
        )
    }
    episode = record["episode"]
    return dict(
        **values,
        score=100 * episode["score"],
        success=int(episode["success"]),
        error=bool(episode.get("error") or record["exit_code"]),
        latency_ms=sum(t["latency_ms"]) / max(1, len(t["latency_ms"])),
        local_steps=sum(c["route_tier"] == "local" for c in t["inferences"]),
        cloud_usd=f"{record['cloud_cost_nusd'] / 1e9:.9f}",
    )


def validate(record, ledger):
    trace = read_json(Path(record["telemetry"][0]))
    if trace["status"] != "ended" or record["video_frames"] != [record["steps"] + 1] * 3:
        raise RuntimeError("incomplete video or telemetry")
    rows = [r for r in ledger.receipts() if r["run_id"] == record["run_id"]]
    local = [r for r in trace["inferences"] if r["route_tier"] == "local"]
    if any(r["cloud_cost_nusd"] != 0 or r["cloud_calls"] or r.get("receipts") for r in local):
        raise RuntimeError("local accounting violated")
    if len(rows) != record["cloud_calls"] or len(rows) > quota(record["method"]):
        raise RuntimeError("inconsistent request count")
    if any(r["charged_nusd"] is None for r in rows) or (
        sum(r["charged_nusd"] for r in rows) != record["cloud_cost_nusd"]
    ):
        raise BudgetDenied("reconciliation required")
    save(Path(record["telemetry_dir"]) / "receipts.json", rows)


def smoke_gate(records, amount):
    edge, cloud, router = records
    if any(
        r["episode"].get("error")
        or r["exit_code"]
        or not r["vlm_calls"]
        or (not r["episode"]["success"] and r["steps"] < 800)
        for r in records
    ):
        return False
    # At least one cloud-capable chain must be clean. Any unreconciled
    # request or provider failure separately halts the entire group in group().
    clean = any(not row["transport_errors"] and not row["parse_errors"] for row in (cloud, router))
    return (
        clean
        and edge["cloud_cost_nusd"] == edge["cloud_calls"] == 0
        and 0 < amount <= SMOKE_CAP_NUSD
        and 0 < router["cloud_calls"] <= 0.75 * cloud["cloud_calls"]
        and router["vlm_calls"] > router["cloud_calls"]
    )


def group(task, seed, phase, ledger, reserve):
    directory = RESULTS / phase / task / f"seed-{seed}"
    lock = directory / "reservation.json"
    if lock.exists():
        raise RuntimeError("group already attempted, preserve original evidence")
    # The greater of the empirical margin and the worst permitted sum stops a half pair.
    worst = sum(quota(m) for m in METHODS) * MAX_REQUEST
    amount = max(worst, reserve)
    precheck(ledger, amount, phase)
    save(
        lock,
        dict(
            before=export(ledger)["committed_nusd"],
            reserved_nusd=amount,
            calibrated_nusd=reserve,
            methods=METHODS,
        ),
    )
    records = []
    for m in METHODS:
        if quota(m):
            precheck(ledger, quota(m) * MAX_REQUEST, phase)
        r = execute(directory / m, task, seed, m, phase)
        validate(r, ledger)
        records.append(r)
        if (RESULTS / "cloud_stop.json").exists():
            raise BudgetDenied("transport stopped")
    matched = compare_initial_views(records)
    if not matched["scene_consistent"]:
        save(directory / "mismatch.json", matched)
        raise RuntimeError("unmatched layout, instruction or initial cameras")
    save(
        directory / "matched.json",
        dict(
            task=task,
            seed=seed,
            runs=[r["run_id"] for r in records],
            **matched,
        ),
    )
    return records


def csv_out(path, rows, fields):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as out:
        w = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)) if rows else fields
        )
        w.writeheader()
        w.writerows(rows)


def tables():
    directory = RESULTS / "validation"
    formal = RESULTS / "formal"
    rows = []
    deltas = []
    for path in sorted(formal.glob("*/seed-*/matched.json")):
        cells = [metrics(read_json(path.parent / m / "record.json")) for m in METHODS]
        edge, cloud, router = cells
        delta = dict(task=edge["task"], seed=edge["seed"], layout_hash=edge["layout_hash"])
        for key in ("score", "success", "cloud_cost_nusd", "cloud_calls", "latency_ms", "steps"):
            delta[key + "_m8_minus_m7"] = router[key] - cloud[key]
        deltas.append(delta)
    # Never reduce the denominator to complete pairs. Started but interrupted
    # cells receive zero score and retain their own failure record and receipts.
    receipts = RESULTS / "cost_ledger.json"
    ledger = read_json(receipts)["receipts"] if receipts.exists() else []
    for path in sorted(formal.glob("*/seed-*/*/*/start.json")):
        start = read_json(path)
        record = path.parent.parent / "record.json"
        if record.exists() and read_json(record)["run_id"] == start["run_id"]:
            row = metrics(read_json(record))
        else:
            charges = [r for r in ledger if r["run_id"] == start["run_id"]]
            cost = sum(c["charged_nusd"] or 0 for c in charges)
            row = {k: start[k] for k in ("task", "seed", "method", "phase", "run_id")}
            row.update(
                score=0,
                success=0,
                error=True,
                cloud_calls=len(charges),
                cloud_cost_nusd=cost,
                cloud_usd=f"{cost / 1e9:.9f}",
            )
            save(path.parent / "interruption.json", dict(reason="no complete cell", **row))
        row["matched"] = (path.parents[2] / "matched.json").exists()
        rows.append(row)
    csv_out(
        directory / "formal-cells.csv",
        rows,
        ["task", "seed", "method", "layout_hash", "score", "success", "cloud_cost_nusd"],
    )
    csv_out(
        directory / "paired-deltas.csv",
        deltas,
        ["task", "seed", "layout_hash", "score_m8_minus_m7", "cloud_cost_nusd_m8_minus_m7"],
    )
    partial = [
        str(p.parent.relative_to(RESULTS))
        for p in formal.glob("*/seed-*/reservation.json")
        if not p.with_name("matched.json").exists()
    ]
    save(
        directory / "denominator.json",
        dict(records=len(rows), paired=len(deltas), interrupted=partial),
    )


def launch(phase, task):
    frozen = read_json(RESULTS / "frozen_c1.json")
    import subprocess

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        not authorized()
        or frozen["source_hash"] != fingerprint()
        or frozen["frozen_c1_commit"] != commit
    ):
        raise BudgetDenied("credential, authorization, or freeze gate")
    ledger = ResponsesLedger(RESULTS / "cloud_budget.sqlite3")
    try:
        if phase == "smoke":
            try:
                with httpx.Client(timeout=60) as client:
                    status = probe(ledger, client)
            except (httpx.HTTPError, KeyError, ValueError, RuntimeError) as exc:
                save(RESULTS / "probe-interruption.json", dict(error=type(exc).__name__))
                print("Probe interrupted", type(exc).__name__, flush=True)
                return
            save(RESULTS / "probe.json", dict(http_status=status))
            print("probe HTTP", status, flush=True)
            if status != 200:
                return
            records = group(task, 0, "smoke", ledger, 0)
            data = export(ledger)
            passed = smoke_gate(records, data["charged_nusd"])
            cost = sum(r["cloud_cost_nusd"] for r in records)
            n, reserve = size_matrix(cost, data["committed_nusd"]) if passed else (0, 0)
            save(
                RESULTS / "smoke/gate.json",
                dict(
                    passed=passed,
                    unit_pair_cost_nusd=cost,
                    smoke_nusd=data["charged_nusd"],
                    seeds=n,
                    reserve_nusd=reserve,
                    results=[metrics(r) for r in records],
                ),
            )
            return
        smoke = read_json(RESULTS / "smoke/gate.json")
        if not smoke["passed"] or (RESULTS / "cloud_stop.json").exists():
            raise BudgetDenied("smoke not qualified")
        schedule = [(t, s) for s in range(smoke["seeds"]) for t in TASKS]
        save(RESULTS / "formal/schedule.json", schedule)
        for task, seed in schedule:
            matched = RESULTS / "formal" / task / f"seed-{seed}" / "matched.json"
            if matched.is_file():
                for m in METHODS:
                    validate(read_json(matched.parent / m / "record.json"), ledger)
                continue
            group(task, seed, "formal", ledger, smoke["reserve_nusd"])
            tables()
    except Exception as exc:
        save(RESULTS / phase / "interruption.json", dict(error=type(exc).__name__))
        raise
    finally:
        export(ledger)
        tables()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "formal", "tables"))
    parser.add_argument("--task", choices=TASKS[:2], default="stack_bowls")
    args = parser.parse_args()
    with (RESULTS / "matrix.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "tables":
            tables()
        else:
            launch(args.phase, args.task)
