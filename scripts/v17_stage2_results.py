"""Reconcile post-authentication C1 receipts and compute matched estimates offline."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from v17_episode import METHODS, TASKS, compare_initial_views, digest, read_json, save
from v17_matrix import csv_out

from bigsmall_harness.evaluation.responses_ledger import token_cost_nusd


def require(ok, label):
    if not ok:
        raise ValueError(label)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def savings(a, b):
    return (a - b) / a if a else None


def summarize(rows):
    def total(key):
        return sum(row[key] for row in rows)

    sums = {
        k: total(k)
        for k in (
            "steps",
            "cloud_cost_nusd",
            "cloud_calls",
            "vlm_calls",
            "local_steps",
            "local_failures",
            "local_507",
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
            "parse_errors",
            "transport_errors",
            "elapsed_s",
            "escalations",
            "valid_replies",
            "inference_ms",
            "valid_ms",
            "local_nusd",
            "error",
        )
    }
    return dict(
        episodes=len(rows),
        score=total("score") / len(rows),
        success=total("success"),
        sr=total("success") / len(rows),
        mean_steps=total("steps") / len(rows),
        latency_ms=ratio(total("inference_ms"), total("vlm_calls")),
        reply_latency_ms=ratio(total("valid_ms"), total("valid_replies")),
        ik_rate=ratio(total("ik_rejections"), total("ik_calls")),
        avg_prompt_per_cell=total("prompt_tokens") / len(rows),
        cloud_usd=f"{total('cloud_cost_nusd') / 1e9:.9f}",
        **sums,
    )


def differences(cells):
    a, b = cells[METHODS[1]], cells[METHODS[2]]
    return dict(
        cost_reduction=savings(a["cloud_cost_nusd"], b["cloud_cost_nusd"]),
        call_reduction=savings(a["cloud_calls"], b["cloud_calls"]),
        retention=ratio(b["score"], a["score"]),
        delta_score=b["score"] - a["score"],
        latency_reduction=savings(a["latency_ms"], b["latency_ms"])
        if b["latency_ms"] is not None
        else None,
        elapsed_reduction=savings(a["elapsed_s"], b["elapsed_s"]),
    )


def audit_ledger(root):
    file = root / "cost_ledger.json"
    fresh = read_json(file)
    cumulative = read_json(root / "cumulative_cost.json")
    require(cumulative["current_ledger_sha256"] == digest(file), "stale billing summary")
    path = (root / "cloud_budget.sqlite3").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [
            dict(x)
            for x in db.execute(
                "SELECT requests.*, deferred_hold_nusd FROM requests LEFT JOIN "
                "deferred_formal_charges USING(request_no) ORDER BY request_no"
            )
        ]
    require(rows == fresh["receipts"], "receipt export")
    by_run = defaultdict(list)
    for i, r in enumerate(rows, 1):
        require(r["request_no"] == i and r["charged_nusd"] is not None, "missing receipt")
        require(
            r["input_tokens"] <= r["input_bound"] and r["output_tokens"] <= r["output_bound"],
            "usage bound",
        )
        require(
            r["charged_nusd"] == token_cost_nusd(r["input_tokens"], r["output_tokens"]),
            "tariff mismatch",
        )
        by_run[r["run_id"]].append(r)
    hold = cumulative["prior_hold_nusd"]
    cost = sum(r["charged_nusd"] for r in rows)
    smoke = sum(r["charged_nusd"] for r in rows if r["phase"] == "smoke")
    require(
        hold == 832000 and fresh["pending"] == 0 and cumulative["prior_pending"] == 1,
        "prior reconciliation",
    )
    require(cost == fresh["charged_nusd"] == cumulative["charged_nusd"], "charge sum")
    require(smoke + hold == cumulative["smoke_committed_nusd"] <= 500000000, "smoke cap")
    require(
        cost + hold == cumulative["committed_nusd"] <= 9500000000 <= fresh["hard_cap_nusd"],
        "total cap",
    )
    require(len(by_run["probe"]) == 1 and by_run["probe"][0]["output_bound"] == 32, "probe")
    return by_run, cumulative


def read_record(folder, method, frozen, receipts):
    record = read_json(folder / method / "record.json")
    run = record["run_id"]
    require(
        record["commit"] == frozen["frozen_c1_commit"]
        and record["source_hash"] == frozen["source_hash"]
        and record["config_hash"] == frozen["config_hashes"][method],
        "source drift",
    )
    require(record["video_frames"] == [record["steps"] + 1] * 3, "video lengths")
    tx = read_json(Path(record["telemetry"][0]))
    stream = Path(record["telemetry_dir"]) / "routing_trace.jsonl"
    calls = [json.loads(line) for line in stream.read_text().splitlines()]
    # The frozen alignment step adds these two geometric outputs after it
    # appends the unmodified request/receipt to the routing journal.
    snapshots = [
        {k: v for k, v in event.items() if k not in ("landing_xyz", "g3_depth_offset_m")}
        for event in tx["inferences"]
    ]
    require(calls == snapshots and len(calls) == record["vlm_calls"], "trace mismatch")
    local = [x for x in calls if x["route_tier"] == "local"]
    require(
        all(
            x["cloud_calls"] == 0 and x["cloud_cost_nusd"] == 0 and not x.get("receipts")
            for x in local
        ),
        "local billing",
    )
    billed = receipts.get(run, [])
    require(
        len(billed) == record["cloud_calls"]
        and sum(r["charged_nusd"] for r in billed) == record["cloud_cost_nusd"],
        "run cost",
    )
    require(
        billed == read_json(Path(record["telemetry_dir"]) / "receipts.json"), "per-run receipts"
    )
    require([r for x in calls for r in x.get("receipts", [])] == billed, "trace receipts")
    require(len(billed) <= dict(zip(METHODS, [0, 18, 7], strict=True))[method], "quota")
    valid = [x for x in calls if not x.get("error")]
    row = {
        key: record[key]
        for key in (
            "task",
            "seed",
            "method",
            "run_id",
            "phase",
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
            "parse_errors",
            "transport_errors",
            "elapsed_s",
            "gpu_peak_used_mib",
        )
    }
    row.update(
        score=100 * record["episode"]["score"],
        success=int(record["episode"]["success"]),
        error=int(bool(record["exit_code"] or record["episode"].get("error"))),
        local_steps=len(local),
        local_nusd=sum(x["cloud_cost_nusd"] for x in local),
        local_failures=sum(bool(x.get("error")) for x in local),
        local_507=sum(x.get("http_status") == 507 for x in local),
        escalations=sum(bool(x.get("early_escalation")) for x in calls),
        valid_replies=len(valid),
        inference_ms=sum(x["latency_ms"] for x in calls),
        valid_ms=sum(x["latency_ms"] for x in valid),
    )
    return record, row


def add_videos(videos, records):
    for rec in records:
        for name in rec["videos"]:
            sha = rec["evidence_sha256"][name]
            require(sha == digest(Path(name)), "video digest")
            videos.append(
                dict(
                    phase=rec["phase"],
                    task=rec["task"],
                    seed=rec["seed"],
                    method=rec["method"],
                    run_id=rec["run_id"],
                    video=name,
                    frames=rec["steps"] + 1,
                    sha256=sha,
                )
            )


def run(root):
    out = root / "validation"
    receipts, totals = audit_ledger(root)
    meta = read_json(root / "frozen_c1.json")
    cells, views, all_summaries, comparisons, videos = [], [], [], [], []
    for phase in ("smoke", "formal"):
        base = root / phase
        for marker in sorted(base.glob("*/seed-*/matched.json")):
            info = read_json(marker)
            pair = [read_record(marker.parent, m, meta, receipts) for m in METHODS]
            records = [r for r, _ in pair]
            require([r["run_id"] for r in records] == info["runs"], "pair ids")
            match = compare_initial_views(records)
            require(
                match["scene_consistent"] and info["layout_hash"] == match["layout_hash"], "layout"
            )
            views.append(
                dict(
                    phase=phase,
                    task=info["task"],
                    seed=info["seed"],
                    layout_hash=info["layout_hash"],
                    exact_rgb=match["identical_rgb"],
                    max_mae=max(max(x["mae"]) for x in match["initial_view_deltas"]),
                    max_p99=max(max(x["p99"]) for x in match["initial_view_deltas"]),
                )
            )
            cells.extend(row for _, row in pair)
            add_videos(videos, records)
        for task in ("all", *TASKS):
            group = [
                r for r in cells if r["phase"] == phase and (task == "all" or r["task"] == task)
            ]
            if not group:
                continue
            summary = {m: summarize([r for r in group if r["method"] == m]) for m in METHODS}
            all_summaries.extend(
                dict(phase=phase, task=task, method=m, **v) for m, v in summary.items()
            )
            comparisons.append(
                dict(phase=phase, task=task, pairs=len(group) // 3, **differences(summary))
            )
    # A paused local-only cell is fully audited but cannot enter a paired contrast.
    unmatched = []
    for path in root.glob("*/*/seed-*/*/record.json"):
        folder = path.parents[1]
        if (folder / "matched.json").exists():
            continue
        rec, row = read_record(folder, path.parent.name, meta, receipts)
        require(row["cloud_calls"] == 0 and row["method"] == METHODS[0], "unpaired cloud run")
        unmatched.append(row["run_id"])
        cells.append(row)
        add_videos(videos, [rec])
    for row in cells:
        row["matched"] = row["run_id"] not in unmatched
    started = Counter(read_json(p)["run_id"] for p in root.glob("*/*/seed-*/*/*/start.json"))
    require(
        started == Counter(x["run_id"] for x in cells),
        "incomplete attempts: retain original denominator and interruption records",
    )
    require(set(receipts) - {"probe"} <= set(started), "unattributed requests")
    for name, rows in (
        ("stage2-summary", all_summaries),
        ("stage2-comparisons", comparisons),
        ("stage2-layouts", views),
        ("video-index", videos),
        ("audited-cells", cells),
    ):
        csv_out(out / (name + ".csv"), rows, ["phase", "task"])
    result = dict(
        started=len(started),
        matched=len(views),
        unpaired_run_ids=unmatched,
        videos=len(videos),
        frames=sum(v["frames"] for v in videos),
        local_steps=sum(x["local_steps"] for x in cells),
        local_nusd=sum(x["local_nusd"] for x in cells),
        charged_nusd=totals["charged_nusd"],
        committed_nusd=totals["committed_nusd"],
    )
    save(out / "stage2-audit.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
