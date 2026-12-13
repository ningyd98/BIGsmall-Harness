"""Compute evaluation-only rollups from completed and interrupted episodes."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from v17_episode import RESULTS, read_json, save
from v17_matrix import csv_out, metrics

OUT = RESULTS / "validation"


def cell(path):
    row = read_json(path)
    t = read_json(Path(row["telemetry"][0]))
    calls = t["inferences"]
    local = [c for c in calls if c.get("route_tier") == "local"]
    if any(
        x.get("cloud_cost_nusd") != 0 or x.get("cloud_calls") or x.get("receipts") for x in local
    ):
        raise ValueError("unreconciled local step")
    effects = t.get("effects", [])
    pick = [e for e in effects if e["kind"] == "APPROACH_AND_GRASP"]
    counts = Counter(e["prior_outcome"] for e in effects)
    step = metrics(row)
    step.update(
        round=path.parents[1].name if row["phase"] == "tuning" else "",
        submitted_picks=sum(b["kind"] == "close" for b in t["blocks"]),
        picks_reviewed=len(pick),
        positive_picks=sum(e["prior_outcome"] == "succeeded" for e in pick),
        positive_effects=counts["succeeded"],
        negative_effects=counts["failed"],
        uncertain_effects=counts["uncertain"],
        g3_offsets=t.get("g3_offsets", 0),
        tracking_misses=t.get("tracking_misses", 0),
        geometry_errors=t["geometry_errors"],
        stall_steps=t["stalled_steps"],
        total_latency_ms=sum(t["latency_ms"]),
        escalations=sum(bool(x.get("early_escalation")) for x in calls),
        quota_reached=t.get("quota_reached", False),
        end_status=t["status"],
        expected_frames=row["steps"] + 1,
        three_videos=row["video_frames"] == [row["steps"] + 1] * 3,
        local_nusd=sum(x["cloud_cost_nusd"] for x in local),
        artifact=str(path.relative_to(RESULTS)),
    )
    if row["phase"] in ("tuning", "c2") and (row["cloud_cost_nusd"] or row["cloud_calls"]):
        raise ValueError("free phase sent a cloud request")
    return step


def summarize():
    paths = sorted(RESULTS.rglob("record.json"))
    rows = [cell(p) for p in paths]
    csv_out(OUT / "all-completed.csv", rows, ["phase", "run_id", "task", "seed", "method", "score"])
    for stage in ["tuning", "smoke"]:
        csv_out(
            OUT / f"{stage}-cells.csv",
            [r for r in rows if r["phase"] == stage],
            ["task", "seed", "method", "score", "success", "cloud_cost_nusd"],
        )
    by_run = {r["run_id"]: r for r in rows}
    failures = []
    for p in sorted(RESULTS.rglob("start.json")):
        start = read_json(p)
        r = by_run.get(start["run_id"])
        if r is None:
            reason = "interrupted"
        elif r["error"] or not r["three_videos"] or r["end_status"] != "ended":
            reason = "incomplete"
        elif r["success"] and not (r["parse_errors"] or r["transport_errors"]):
            continue
        elif not r["success"]:
            reason = "partial score" if r["score"] else "zero score"
        else:
            reason = "success with model errors"
        event = dict(
            run_id=start["run_id"],
            phase=start["phase"],
            task=start["task"],
            seed=start["seed"],
            method=start["method"],
            reason=reason,
            score=r["score"] if r else 0,
            success=r["success"] if r else 0,
            transport=r["transport_errors"] if r else None,
            schema=r["parse_errors"] if r else None,
            evidence=str(p.parent.relative_to(RESULTS)),
        )
        save(OUT / "exceptions" / f"{start['run_id']}.json", event)
        failures.append(event)
    csv_out(OUT / "exceptions.csv", failures, ["run_id", "reason"])
    print(
        "records",
        len(rows),
        "videos",
        sum(r["three_videos"] * 3 for r in rows),
        "exceptions",
        len(failures),
        "local",
        sum(r["local_steps"] for r in rows),
        "local_nusd",
        sum(r["local_nusd"] for r in rows),
    )
    return rows


def keyframes(record, selected, output, width=304):
    """Extract synchronized, numbered video frames for the reported observations."""
    r = read_json(record)
    if not 0 <= min(selected) <= max(selected) <= r["steps"]:
        raise ValueError("invalid scientific figure indices")
    columns = []
    for path in r["videos"]:
        video = cv2.VideoCapture(path)
        tiles = []
        for i in range(max(selected) + 1):
            ok, frame = video.read()
            if not ok:
                raise ValueError("incomplete evidence")
            if i in selected:
                tile = cv2.resize(frame, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(
                    tile, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
                )
                tiles.append(tile)
        video.release()
        columns.append(np.vstack(tiles))
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(columns) != 3 or not cv2.imwrite(
        str(output), np.hstack(columns), [cv2.IMWRITE_JPEG_QUALITY, 88]
    ):
        raise ValueError("figure output failed")


if __name__ == "__main__":
    summarize()
