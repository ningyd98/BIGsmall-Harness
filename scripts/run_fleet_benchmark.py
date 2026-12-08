#!/usr/bin/env python3
"""Local-only fleet pressure benchmark for 4/8/10 robots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bigsmall_harness.fleet import FleetGateway


def run(robots: int, tasks: int) -> dict[str, float | int]:
    gateway = FleetGateway(robots=robots, hourly_cap_usd=3.0, daily_cap_usd=25.0)
    available = {f"robot-{i:02d}": 0.0 for i in range(1, robots + 1)}
    waits: list[float] = []
    cloud_calls = 0
    for index in range(tasks):
        robot = f"robot-{index % robots + 1:02d}"
        decision = gateway.submit(
            task_id=f"task-{index}",
            robot_id=robot,
            urgency=float(index % 3),
            complexity=0.72 if index % 5 == 0 else 0.32,
            instruction="pick and place the target into the goal",
            scene_signature=f"scene-{index % 4}",
        )
        now = float(index) * 0.01
        wait = max(0.0, available[robot] - now)
        waits.append(wait)
        duration = 0.02 if decision.cache_hit else (0.18 if decision.tier == "cloud" else 0.08)
        available[robot] = max(now, available[robot]) + duration
        if decision.tier == "cloud":
            gateway.governor.charge(cost_usd=0.005)
            cloud_calls += 1
    waits.sort()
    p95 = waits[min(len(waits) - 1, int(0.95 * len(waits)))] if waits else 0.0
    horizon = max(available.values())
    metrics = gateway.metrics()
    return {
        "robots": robots,
        "tasks": tasks,
        "throughput_tasks_per_s": round(tasks / horizon, 4) if horizon else 0.0,
        "queue_p95_s": round(p95, 4),
        "cache_hit_rate": round(metrics["cache_hit_rate"], 4),
        "cloud_calls": cloud_calls,
        "local_degraded": metrics["local_degraded"],
        "estimated_annual_tco_usd": round(cloud_calls * 0.005 * 365, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", type=int, nargs="+", default=[4, 8, 10])
    parser.add_argument("--tasks", type=int, default=120)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rows = [run(robots, args.tasks) for robots in args.robots]
    payload = {"tasks_per_robot_run": args.tasks, "results": rows}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
