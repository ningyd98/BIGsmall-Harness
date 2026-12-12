"""Summarize fixed-denominator RoboDojo experiments with paired and pooled estimates."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

COUNTERS = (
    "steps",
    "elapsed_s",
    "vlm_calls",
    "vlm_responses",
    "images_sent_count",
    "parse_errors",
    "inference_errors",
    "transport_errors",
    "geometry_errors",
    "safety_blocks",
    "safety_clips",
    "g3_interventions",
    "g4_recoveries",
    "verified_subgoals",
    "completed_resubmissions",
    "manipulation_dispatches",
    "duplicate_dispatches",
    "g4_duplicate_blocks",
    "middleware_holds",
    "manipulation_proposals",
    "stalled_steps",
    "tracking_stalls",
    "visual_stall_blocks",
    "ik_rejects",
    "ik_calls",
    "timed_responses",
    "response_latency_sum_ms",
    "prompt_tokens",
    "completion_tokens",
    "responses_with_prompt_usage",
    "responses_with_completion_usage",
    "prior_failed_verdicts",
    "cloud_cost_usd",
)
METRICS = (
    "score",
    "success_pct",
    *COUNTERS,
    "gpu_peak_used_mib",
    "step_hz_wall",
    "latency_ms",
    "prompt_tokens_per_call",
    "completion_tokens_per_s",
    "completed_resubmission_rate",
    "ik_rejection_rate",
    "repeated_proposal_rate",
)
_RATIOS = {
    "step_hz_wall": ("steps", "elapsed_s"),
    "latency_ms": ("response_latency_sum_ms", "timed_responses"),
    "prompt_tokens_per_call": ("prompt_tokens", "vlm_responses"),
    "completed_resubmission_rate": ("duplicate_dispatches", "manipulation_dispatches"),
    "ik_rejection_rate": ("ik_rejects", "ik_calls"),
    "repeated_proposal_rate": ("completed_resubmissions", "manipulation_proposals"),
}
_EVIDENCE = {
    "ik_rejects": "solver_rejections",
    "tracking_stalls": "proprioceptive_stall_blocks",
    "visual_stall_blocks": "visual_stall_blocks",
    "parse_errors": "invalid_model_json",
    "inference_errors": "model_request_failure",
    "prior_failed_verdicts": "vlm_reported_failure",
    "safety_blocks": "shield_held_frames",
    "safety_clips": "shield_clips",
    "g3_interventions": "g3_interventions",
    "g4_recoveries": "g4_repair_requests",
    "completed_resubmissions": "repeated_subgoal_requests",
    "geometry_errors": "projection_errors",
}


def load(path):
    return json.loads(path.read_text())


def ratio(num, denom):
    return num / denom if num is not None and denom else None


def complete_sum(rows, key):
    """Never silently treat an absent count or usage report as zero."""
    return sum(r[key] for r in rows) if rows and all(r.get(key) is not None for r in rows) else None


def rates(counts):
    values = {key: ratio(counts.get(a), counts.get(b)) for key, (a, b) in _RATIOS.items()}
    latency = counts.get("response_latency_sum_ms")
    values["completion_tokens_per_s"] = ratio(
        counts.get("completion_tokens"), latency / 1000 if latency is not None else None
    )
    return values


def inference_usage(trace):
    calls = trace.get("inferences")
    if not isinstance(calls, list) or len(calls) != trace.get("vlm_calls"):
        return {}
    if any(not isinstance(call, dict) or "error" not in call for call in calls):
        return {}
    responses = [call for call in calls if call["error"] != "transport"]
    timed = [r for r in responses if r.get("latency_ms") is not None]
    usage = {
        "vlm_responses": len(responses),
        "transport_errors": len(calls) - len(responses),
        "timed_responses": len(timed),
        "response_latency_sum_ms": (
            sum(r["latency_ms"] for r in timed) if len(timed) == len(responses) else None
        ),
        "prior_failed_verdicts": sum(
            "previous_effect_verified" in r
            and (r.get("decision") or {}).get("prior_outcome") == "failed"
            for r in responses
        ),
    }
    for token in ("prompt", "completion"):
        key = f"{token}_tokens"
        reported = [r[key] for r in responses if r.get(key) is not None]
        usage[f"responses_with_{token}_usage"] = len(reported)
        usage[key] = sum(reported) if len(reported) == len(responses) else None
    return usage


def signals(row):
    if row.get("success_pct") == 100:
        return []
    if row.get("score") is None:
        return ["unscored"]
    found = [label for key, label in _EVIDENCE.items() if (row.get(key) or 0) > 0]
    if row.get("error"):
        found.append("official_error")
    if row.get("first_done_frame") is not None:
        found.append("planner_declared_done")
    return found or ["no_specific_failure_evidence"]


def archived_record(path, archive):
    """Translate legacy absolute telemetry paths without modifying the original record."""
    record = load(path)
    old_root = Path(load(archive / "inventory.json")["old_root"])

    def remap(value):
        return str(archive / Path(value).relative_to(old_root))

    record["telemetry_dir"] = remap(record["telemetry_dir"])
    record["telemetry"] = [remap(p) for p in record["telemetry"]]
    return record


def flatten(record):
    ep = record["episode"]
    files = record.get("telemetry", [])
    path = Path(files[0]) if len(files) == 1 else None
    trace = load(path) if path and path.is_file() else {}
    ik_file = Path(record["telemetry_dir"]) / "client_ik.json"
    ik = load(ik_file) if ik_file.is_file() else {}
    row = {key: trace.get(key) for key in COUNTERS}
    # Reconstruct token usage from responses. Legacy totals can contain zeros for absent usage.
    for field in ("prompt_tokens", "completion_tokens"):
        row[field] = None
    row.update(inference_usage(trace))
    if row["manipulation_dispatches"] is not None and row["middleware_holds"] is not None:
        row["manipulation_proposals"] = row["manipulation_dispatches"] + row["middleware_holds"]
    row.update(
        {
            key: record.get(key)
            for key in (
                "task",
                "seed",
                "method",
                "dimension",
                "steps",
                "elapsed_s",
                "gpu_peak_used_mib",
                "run_id",
            )
        }
    )
    blocks = trace.get("blocks", [])
    errors = [
        b["waypoint_position_error_m"]
        for b in blocks
        if b.get("waypoint_position_error_m") is not None
    ]
    row.update(
        model=trace.get("model"),
        enable_thinking=trace.get("enable_thinking"),
        source_hash=record.get("source_hash"),
        config_hash=record.get("config_hash"),
        ik_rejects=ik.get("ik_rejections"),
        ik_calls=ik.get("ik_calls"),
        layout=ep["layout_id"],
        score=100 * ep["score"],
        success_pct=100 * ep["success"],
        error=ep.get("error"),
        instruction_sha256=trace.get("instruction_sha256"),
        official=record.get("official_result"),
        telemetry=str(path) if path else None,
        ik_evidence=str(ik_file) if ik else None,
        reused_from=record.get("reused_from"),
        first_done_frame=next(
            (b.get("first_frame") for b in blocks if b.get("kind") == "DONE"), None
        ),
        max_waypoint_position_error_m=max(errors, default=None),
        left_ee_distance_m=(trace.get("ee_actual_distance_m") or {}).get("left"),
        right_ee_distance_m=(trace.get("ee_actual_distance_m") or {}).get("right"),
    )
    row.update(rates(row))
    row["failure_signals"] = "|".join(signals(row))
    return row


def pair_difference(raw, full):
    for key in (
        "task",
        "seed",
        "layout",
        "instruction_sha256",
        "model",
        "enable_thinking",
        "source_hash",
    ):
        if full.get(key) != raw.get(key) or raw.get(key) is None:
            raise ValueError(f"Unmatched {key}")
    if full.get("score") is None or raw.get("score") is None:
        raise ValueError("Unscored pair")
    return {
        key: full[key] - raw[key]
        if raw.get(key) is not None and full.get(key) is not None
        else None
        for key in METRICS
    }


def aggregate(rows):
    counts = {key: complete_sum(rows, key) for key in COUNTERS}
    peaks = [r["gpu_peak_used_mib"] for r in rows if r.get("gpu_peak_used_mib") is not None]
    measured = [r for r in rows if r.get("score") is not None]
    return {
        "scheduled": len(rows),
        "scored": len(measured),
        "successes": sum(r["success_pct"] == 100 for r in measured),
        "failures": sum(r["success_pct"] == 0 for r in measured),
        "means": {
            key: mean(r[key] for r in rows)
            if rows and all(r.get(key) is not None for r in rows)
            else None
            for key in METRICS
        },
        "totals": counts,
        "pooled": rates(counts),
        "max_device_used_mib": max(peaks) if peaks and len(peaks) == len(rows) else None,
        "failure_signal_episodes": dict(Counter(label for r in rows for label in signals(r))),
    }


def pair_summary(rows):
    index = {(r["task"], r["seed"], r["method"]): r for r in rows}
    pairs = []
    for task, seed in dict.fromkeys((r["task"], r["seed"]) for r in rows):
        pair = {"task": task, "seed": seed}
        try:
            raw, full = index[task, seed, "raw"], index[task, seed, "full"]
            pair["delta_full_minus_raw"] = pair_difference(raw, full)
            pair["layout"], pair["instruction_sha256"] = raw["layout"], raw["instruction_sha256"]
        except KeyError as exc:
            pair["unmatched"] = f"Missing scheduled arm {exc}"
        except ValueError as exc:
            pair["unmatched"] = str(exc)
        pairs.append(pair)
    deltas = [p.get("delta_full_minus_raw", {}) for p in pairs]
    return pairs, {
        "scheduled_pairs": len(pairs),
        "matched_pairs": sum(bool(d) for d in deltas),
        "measured_pairs_by_metric": {k: sum(d.get(k) is not None for d in deltas) for k in METRICS},
        "mean_delta_full_minus_raw": {
            k: mean(d[k] for d in deltas)
            if deltas and all(d.get(k) is not None for d in deltas)
            else None
            for k in METRICS
        },
    }


def summarize(directory, paired):
    cells = load(directory / "schedule.json")
    if len({tuple(c) for c in cells}) != len(cells):
        raise ValueError("Duplicate scheduled cell")
    rows = []
    for task, seed, method in cells:
        path = directory / task / f"seed-{seed}" / method / "record.json"
        if path.is_file():
            row = flatten(load(path))
            if (row["task"], row["seed"], row["method"]) != (task, seed, method):
                raise ValueError(f"Record does not match scheduled cell: {path}")
        else:
            row = {
                "task": task,
                "seed": seed,
                "method": method,
                "error": "no official episode",
                "failure_signals": "unscored",
            }
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "episodes.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    pairs, overall = pair_summary(rows) if paired else ([], None)
    summary = {
        **aggregate(rows),
        "per_task": [
            {
                "task": t,
                "method": m,
                **aggregate([r for r in rows if r["task"] == t and r["method"] == m]),
            }
            for t, m in dict.fromkeys((r["task"], r["method"]) for r in rows)
        ],
        "per_method": [
            {"method": m, **aggregate([r for r in rows if r["method"] == m])}
            for m in dict.fromkeys(r["method"] for r in rows)
        ],
        "paired_differences": pairs,
        "paired_overall": overall,
        "failure_evidence": [
            {
                **{
                    k: r.get(k)
                    for k in (
                        "task",
                        "seed",
                        "method",
                        "score",
                        "layout",
                        "error",
                        "run_id",
                        "official",
                        "telemetry",
                        "ik_evidence",
                        "first_done_frame",
                        "max_waypoint_position_error_m",
                        "left_ee_distance_m",
                        "right_ee_distance_m",
                        *_EVIDENCE,
                    )
                },
                "signals": signals(r),
            }
            for r in rows
            if r.get("success_pct") != 100
        ],
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def inventory(root):
    manifest = root / "FREEZE.sha256.json"
    values = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != manifest and p.suffix.lower() in {".json", ".csv", ".md", ".txt"}
    }
    return values


def freeze(root):
    manifest = root / "FREEZE.sha256.json"
    manifest.write_text(json.dumps(inventory(root), indent=2, sort_keys=True) + "\n")
    if load(manifest) != inventory(root):
        raise ValueError("Freeze verification failed")


def validate_matrix(root, protocol):
    frozen = load(root / "cohort.json")
    candidate = load(root / protocol.STAGES["smoke"] / "cohort.json")
    protocol.verify_smoke_cohort(candidate, frozen)
    if (
        frozen["model"] != protocol.MODEL
        or frozen["enable_thinking"] is not False
        or frozen["config_hashes"] != protocol.configurations()
    ):
        raise ValueError("Invalid cohort")
    for stage, name in protocol.STAGES.items():
        directory = root / name
        cells = protocol.schedule(stage)
        if list(map(tuple, load(directory / "schedule.json"))) != cells:
            raise ValueError(f"Unexpected schedule: {name}")
        for task, seed, method in cells:
            relative = Path(task) / f"seed-{seed}" / method / "record.json"
            record = load(directory / relative)
            cohort = candidate if stage == "smoke" else frozen
            trace = protocol.verify_record(record, (task, seed, method), cohort)
            if stage == "smoke":
                protocol.smoke_gate(record, trace)
            if stage == "tier2" and method == "full" and seed in (0, 1):
                source = root / protocol.STAGES["tier1"] / relative
                if record != {**load(source), "reused_from": str(source)}:
                    raise ValueError("Invalid cross-tier reuse")
            elif record.get("reused_from"):
                raise ValueError("Unexpected cross-tier reuse")
        summary = load(directory / "summary.json")
        if summary["scored"] != len(cells) or summary["totals"]["cloud_cost_usd"] != 0:
            raise ValueError("Incomplete matrix or unexpected cost")
        if stage == "tier2" and summary["paired_overall"]["matched_pairs"] != 9:
            raise ValueError("Incomplete pairing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    import v16_robodojo_eval as protocol

    args.root = args.root.absolute()
    for name in protocol.STAGES.values():
        directory = args.root / name
        if (directory / "schedule.json").is_file():
            summarize(directory, paired=name == "tier2_ablation")
    if args.freeze:
        validate_matrix(args.root, protocol)
        freeze(args.root)


if __name__ == "__main__":
    main()
