"""Self-contained offline HTML trajectory inspector inspired by roborsi-trajectory."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def export_trajectory_html(
    events_jsonl: Path,
    output_dir: Path,
    *,
    result_json: Path | None = None,
) -> Path:
    """Render an offline single-file HTML timeline for trace/events.jsonl."""
    if not events_jsonl.is_file():
        raise FileNotFoundError(f"trace events file not found: {events_jsonl}")
    output_dir.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = [
        json.loads(line)
        for line in events_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary: dict[str, Any] = {}
    if result_json is not None and result_json.is_file():
        summary = json.loads(result_json.read_text(encoding="utf-8"))

    cloud_edge = f"{summary.get('cloud_requests', 0)} / {summary.get('edge_requests', 0)}"
    kpi_items = [
        ("Run / Case", f"{summary.get('run_id', '-')} / {summary.get('case_id', '-')}"),
        ("Benchmark", str(summary.get("benchmark", "-"))),
        ("Status", str(summary.get("status", "-"))),
        ("Physical Success", str(summary.get("physical_success", "-"))),
        ("Sim Duration (s)", str(summary.get("sim_duration_s", "-"))),
        ("Cloud / Edge Calls", cloud_edge),
        ("Gate Rejections", str(summary.get("gate_rejections", 0))),
        ("Irreversible Resubmits", str(summary.get("completed_resubmissions", 0))),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='k'>{html.escape(k)}</div>"
        f"<div class='v'>{html.escape(v)}</div></div>"
        for k, v in kpi_items
    )

    rows_html: list[str] = []
    for ev in events:
        turn = html.escape(str(ev.get("turn", "-")))
        sim_t = html.escape(str(ev.get("sim_time_s", "-")))
        kind = html.escape(str(ev.get("event", "-")))
        detail = html.escape(json.dumps(ev, ensure_ascii=False, sort_keys=True))
        badge_cls = "ok" if ev.get("accepted", True) and kind != "pre_action_blocked" else "warn"
        rows_html.append(
            f"<tr><td>{turn}</td><td>{sim_t}s</td>"
            f"<td><span class='badge {badge_cls}'>{kind}</span></td>"
            f"<td><pre>{detail}</pre></td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BIGsmall-Harness Trajectory Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, sans-serif;
    margin: 24px; background: #0f172a; color: #e2e8f0;
  }}
  h1 {{ margin-top: 0; font-size: 22px; }}
  .kpis {{
    display: grid; gap: 12px; margin-bottom: 24px;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  }}
  .kpi {{
    background: #1e293b; border: 1px solid #334155;
    border-radius: 8px; padding: 12px;
  }}
  .k {{ font-size: 12px; color: #94a3b8; }}
  .v {{ font-size: 16px; font-weight: 600; margin-top: 4px; }}
  table {{
    width: 100%; border-collapse: collapse;
    background: #1e293b; border-radius: 8px; overflow: hidden;
  }}
  th, td {{
    border-bottom: 1px solid #334155; padding: 10px;
    text-align: left; vertical-align: top;
  }}
  th {{ background: #0b1220; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
  pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-size: 12px; color: #cbd5e1;
  }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.ok {{ background: #065f46; color: #a7f3d0; }}
  .badge.warn {{ background: #7f1d1d; color: #fecaca; }}
</style>
</head>
<body>
  <h1>BIGsmall-Harness Trajectory Inspector</h1>
  <div class="kpis">{kpi_html}</div>
  <table>
    <thead><tr><th>Turn</th><th>Sim Time</th><th>Event</th><th>Payload</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
</body>
</html>
"""
    index_path = output_dir / "index.html"
    index_path.write_text(doc, encoding="utf-8")
    return index_path
