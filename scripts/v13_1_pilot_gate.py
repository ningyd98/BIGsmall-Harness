#!/usr/bin/env python3
"""v1.3.1 Pilot 七项硬门禁；读取 results/v13_1/pilot 并打印真实指标。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "v13_1" / "pilot"


def cases() -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(PILOT.glob("*/cases/*/result.json"))
    ]


def main() -> int:
    records = cases()
    sources = [str(item.get("planner_source") or "") for item in records]
    route = sum(source == "route_fallback" for source in sources)
    route_rate = route / len(records) if records else 0.0
    images = [int(item.get("images_sent_count", 0)) for item in records]
    missing_images = sum(value < 1 for value in images)
    camera1 = [
        item for item in records if item["provenance"]["agent_id"].startswith("M7_single_view")
    ]
    single_ok = (
        all(item.get("camera_ids_used") == ["overhead_rgbd"] for item in camera1)
        and len(camera1) > 0
    )
    m4_c2 = [
        item
        for item in records
        if item["provenance"]["agent_id"].startswith("M4") and item["task_id"] == "S-C2"
    ]
    m4_d2_slip = [
        item
        for item in records
        if item["provenance"]["agent_id"].startswith("M4")
        and item["task_id"] == "S-D2"
        and item["seed"] % 2 == 0
    ]
    m4_ok = bool(m4_c2) and all(int(item["cloud_requests"]) >= 2 for item in m4_c2)
    m4_ok = (
        m4_ok and bool(m4_d2_slip) and all(int(item["cloud_requests"]) >= 2 for item in m4_d2_slip)
    )
    no_shield = [
        item for item in records if item["provenance"]["agent_id"].startswith("M7_no_shield")
    ]
    no_shield_d1 = [
        int(item["native_metrics"].get("arm_collisions", 0))
        for item in no_shield
        if item["task_id"] == "S-D1"
    ]
    no_shield_a2 = [item for item in no_shield if item["task_id"] == "S-A2"]
    no_shield_ok = (
        bool(no_shield_d1)
        and min(no_shield_d1) > 0
        and bool(no_shield_a2)
        and all(item["native_metrics"].get("mtl_soft_violation") for item in no_shield_a2)
    )
    c1 = [item for item in records if item["task_id"] == "S-C1"]
    c1_30 = [item for item in c1 if "_30" in item["run_id"]]
    c1_45 = [item for item in c1 if "_45" in item["run_id"]]
    c1_ok = any(item["native_metrics"].get("workpiece_slid_out") for item in c1_45) and (
        sum(bool(item["physical_success"]) for item in c1_45)
        <= sum(bool(item["physical_success"]) for item in c1_30)
    )
    telemetry_ok = True
    for item in records:
        native = item["native_metrics"]
        telemetry_ok = telemetry_ok and int(item.get("mj_step_count", 0)) > 0
        telemetry_ok = telemetry_ok and int(item.get("render_frames", 0)) > 0
        telemetry_ok = telemetry_ok and native.get("min_clearance_m") is not None
        telemetry_ok = telemetry_ok and "hold_steps" in native
    moka_ok = all(
        not bool(item.get("moka_overlay_applied"))
        for item in records
        if item["provenance"]["agent_id"].startswith("M7_no_moka")
    )
    checks = {
        "cases": len(records),
        "route_fallback": route,
        "route_rate": round(route_rate, 6),
        "route_le_5pct": route_rate <= 0.05,
        "images_min": min(images) if images else 0,
        "images_sent_ok": missing_images == 0,
        "single_view_camera_ok": single_ok,
        "m4_cloud_ok": m4_ok,
        "m4_c2_cloud": [int(item["cloud_requests"]) for item in m4_c2],
        "m4_d2_slip_cloud": [int(item["cloud_requests"]) for item in m4_d2_slip],
        "no_shield_ok": no_shield_ok,
        "no_shield_d1_collisions": no_shield_d1,
        "no_shield_a2_mtl": [
            bool(item["native_metrics"].get("mtl_soft_violation")) for item in no_shield_a2
        ],
        "c1_slide_ok": c1_ok,
        "c1_30_success": sum(bool(item["physical_success"]) for item in c1_30),
        "c1_45_success": sum(bool(item["physical_success"]) for item in c1_45),
        "telemetry_ok": telemetry_ok,
        "no_moka_overlay_ok": moka_ok,
    }
    checks["all_pass"] = all(
        bool(checks[key])
        for key in (
            "route_le_5pct",
            "images_sent_ok",
            "single_view_camera_ok",
            "m4_cloud_ok",
            "no_shield_ok",
            "c1_slide_ok",
            "telemetry_ok",
            "no_moka_overlay_ok",
        )
    )
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0 if checks["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
