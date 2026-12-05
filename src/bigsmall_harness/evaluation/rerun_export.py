"""Export BIGsmall-Harness episode traces into Rerun (.rrd) recordings for 3D/timeline review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_trajectory_rerun(
    events_jsonl: Path,
    output_rrd: Path,
    *,
    result_json: Path | None = None,
) -> Path:
    """Write a Rerun .rrd recording from trace/events.jsonl and optional result.json."""
    import rerun as rr

    if not events_jsonl.is_file():
        raise FileNotFoundError(f"trace events file not found: {events_jsonl}")
    output_rrd.parent.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = [
        json.loads(line)
        for line in events_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary: dict[str, Any] = {}
    if result_json is not None and result_json.is_file():
        summary = json.loads(result_json.read_text(encoding="utf-8"))

    benchmark = str(summary.get("benchmark", "episode")).replace("/", "-")
    case_id = str(summary.get("case_id", "trace")).replace("/", "-")
    rec_name = f"bigsmall-harness-{benchmark}-{case_id}"
    rr.init(rec_name)
    rr.save(str(output_rrd))

    if summary:
        rr.log("episode/summary", rr.TextDocument(json.dumps(summary, indent=2, sort_keys=True)))

    for idx, ev in enumerate(events):
        sim_t = float(ev.get("sim_time_s", idx * 0.1))
        rr.set_time("sim_time_s", duration=sim_t)
        rr.set_time("turn", sequence=int(ev.get("turn", idx)))
        rr.log("episode/events", rr.TextLog(json.dumps(ev, sort_keys=True)))
        rr.log("metrics/accepted", rr.Scalars([1.0 if ev.get("accepted", True) else 0.0]))
        wait = ev.get("wait") or {}
        if isinstance(wait, dict) and "total_hold_s" in wait:
            rr.log("metrics/world_clock_hold_s", rr.Scalars([float(wait["total_hold_s"])]))

    return output_rrd
