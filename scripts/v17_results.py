"""Offline cross-checks and video index for the frozen X5 research cohorts."""

import csv
from collections import Counter
from pathlib import Path

from v17_episode import RESULTS, compare_initial_views, digest, read_json, save
from v17_evidence import keyframes, summarize
from v17_matrix import csv_out

C2 = RESULTS / "c2_vla"
OUT = RESULTS / "validation"
KEYS = (
    "score",
    "success",
    "steps",
    "elapsed_s",
    "vlm_calls",
    "transport_errors",
    "parse_errors",
    "reprompts",
    "vla_calls",
    "vla_rejections",
    "bimanual_violations",
    "safety_blocks",
    "safety_clips",
    "stall_events",
    "recovered_stalls",
    "ik_calls",
    "ik_rejections",
    "g3_interventions",
    "g4_recoveries",
    "g4_duplicate_blocks",
    "verified_subgoals",
    "cloud_cost_nusd",
)


def video_index(cells):
    rows = []
    for cell in cells:
        path = RESULTS / cell["artifact"]
        rec = read_json(path)
        trace = read_json(Path(rec["telemetry"][0]))
        if cell["phase"] == "c2":
            cohort = read_json(C2 / ("cohort-seed1.json" if cell["seed"] else "cohort.json"))
            if (
                rec["source_hash"] != cohort["source_hash"]
                or rec["config_hash"] != cohort["config"][cell["method"]]
                or rec["seed"] not in cohort["seeds"]
                or trace["vla_calls"] == 0
            ):
                raise RuntimeError("X-VLA cohort mismatch")
            frames = sorted({round(cell["steps"] * j / 6) for j in range(7)})
            keyframes(path, frames, path.with_name("evidence.jpg"), width=232)
        if not cell["three_videos"] or trace["observed_frames"] != cell["steps"] + 1:
            raise RuntimeError("incomplete video or missing observations")
        for index, name in enumerate(rec["videos"]):
            camera = ("cam_head", "cam_left_wrist", "cam_right_wrist")[index]
            if camera not in Path(name).name:
                raise RuntimeError("unexpected camera order")
            rows.append(
                dict(
                    phase=cell["phase"],
                    task=cell["task"],
                    seed=cell["seed"],
                    method=cell["method"],
                    run_id=cell["run_id"],
                    score=cell["score"],
                    camera=camera,
                    frames=rec["video_frames"][index],
                    video=name,
                    sha256=rec["evidence_sha256"][name],
                    record=cell["artifact"],
                )
            )
    csv_out(OUT / "video-index.csv", rows, ["run_id", "video"])
    return rows


def method_totals(rows, scope):
    """Score every attempt in scope. Do not impute missing telemetry as observed zero."""
    summaries = []
    for method in sorted({row["method"] for row in rows}):
        group = [row for row in rows if row["method"] == method]
        complete = [row for row in group if row.get("vla_ms")]
        totals = {
            k: sum(float(row[k]) for row in group if row.get(k) not in (None, "")) for k in KEYS
        }
        timings = sum(float(row["vla_ms"]) * int(row["vla_calls"]) for row in complete)
        summaries.append(
            dict(
                scope=scope,
                method=method,
                episodes=len(group),
                telemetry_episodes=len(complete),
                errors=sum(row["error"] == "True" for row in group),
                mean_score=totals["score"] / len(group),
                sr=totals["success"] / len(group),
                peak_mib=max((int(row["gpu_peak_used_mib"]) for row in complete), default=None),
                mean_vla_ms=timings / totals["vla_calls"] if totals["vla_calls"] else None,
                **totals,
            )
        )
    return summaries


def vla_summary():
    with (C2 / "paired-vla-results.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_run = {row["run_id"]: row for row in rows}
    starts = sorted(
        (read_json(p) for p in C2.glob("paired/*/seed-*/*/*/start.json")), key=lambda x: x["run_id"]
    )
    if len(by_run) != len(rows) or Counter(by_run.keys()) != Counter(x["run_id"] for x in starts):
        raise RuntimeError("C2: missing, duplicate or unregistered attempt")
    first = {}
    for start in starts:
        first.setdefault((start["task"], start["seed"], start["method"]), by_run[start["run_id"]])
    paired = [row for row in rows if row["matched"] == "True"]
    summaries = [
        *method_totals(rows, "all_attempts"),
        *method_totals(list(first.values()), "first_attempt_per_cell"),
        *method_totals(paired, "completed_pairs"),
    ]
    csv_out(C2 / "method-totals.csv", summaries, ["method", "episodes"])
    paired_ids = set()
    differences = []
    for pair in sorted(C2.glob("paired/*/seed-*/matched.json")):
        marker = read_json(pair)
        raw, hybrid = [by_run[k] for k in marker["runs"]]
        if raw["method"] != "Raw_VLA" or hybrid["method"] != "Hybrid_VLA_BIGsmall":
            raise RuntimeError("unknown pair order")
        records = [read_json(pair.parent / x["method"] / "record.json") for x in (raw, hybrid)]
        if [rec["run_id"] for rec in records] != marker["runs"] or paired_ids.intersection(
            marker["runs"]
        ):
            raise RuntimeError("C2: pair marker mismatch")
        paired_ids.update(marker["runs"])
        check = compare_initial_views(records)
        if (
            not check["scene_consistent"]
            or check["layout_hash"] != marker["layout_hash"]
            or check["initial_view_deltas"] != marker["initial_view_deltas"]
        ):
            raise RuntimeError("initial frames changed")
        views = check["initial_view_deltas"][0]
        differences.append(
            dict(
                task=raw["task"],
                seed=raw["seed"],
                layout_hash=check["layout_hash"],
                identical_rgb=check["identical_rgb"],
                worst_mae=max(views["mae"]),
                worst_p99=max(views["p99"]),
                **{
                    k + "_hybrid_minus_raw": round(float(hybrid[k]) - float(raw[k]), 9)
                    for k in KEYS
                },
            )
        )
    if paired_ids != {row["run_id"] for row in paired}:
        raise RuntimeError("unexpected pairing of interrupted run")
    csv_out(C2 / "paired-deltas.csv", differences, ["task", "seed", "layout_hash"])
    return len(differences)


def audit():
    cells = summarize()
    videos = video_index(cells)
    started = [read_json(p)["run_id"] for p in RESULTS.rglob("start.json")]
    counts = Counter(started)
    missing = sorted(set(counts) - {row["run_id"] for row in cells})
    if len(counts) != len(started) or any(row["run_id"] not in counts for row in cells):
        raise RuntimeError("run id mismatch")
    n = vla_summary()
    bill = RESULTS / "cost_ledger.json"
    ledger = read_json(bill)
    data = dict(
        started=len(started),
        records=len(cells),
        interrupted=missing,
        c2_pairs=n,
        videos=len(videos),
        total_frames=sum(row["frames"] for row in videos),
        records_by_phase=dict(Counter(row["phase"] for row in cells)),
        local_requests=sum(row["local_steps"] for row in cells),
        local_nusd=sum(row["local_nusd"] for row in cells),
        interrupted_count=len(missing),
        observed_errors=sum(int(row["error"]) for row in cells),
        ledger_sha256=digest(bill),
        charged_nusd=ledger["charged_nusd"],
        committed_nusd=ledger["committed_nusd"],
        pending=ledger["pending"],
    )
    save(OUT / "cross-check.json", data)
    print(data)


if __name__ == "__main__":
    audit()
