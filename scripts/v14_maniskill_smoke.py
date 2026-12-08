#!/usr/bin/env python3
"""Run three real ManiSkill3 seeds through the zero-GT adapter."""

from __future__ import annotations

import json
from pathlib import Path

from bigsmall_harness.envs.maniskill_adapter import ManiSkillBenchmarkAdapter
from bigsmall_harness.schemas import ActionPayload


def main() -> int:
    out = Path(__file__).resolve().parents[1] / "results" / "v14" / "maniskill3_3seed.json"
    adapter = ManiSkillBenchmarkAdapter()
    rows = []
    try:
        for seed in (0, 1, 2):
            observation = adapter.start_episode(
                task_id="PickCube-v1", seed=seed, episode_id=f"v14-maniskill-{seed}"
            )
            feedback = adapter.step(
                ActionPayload(
                    action_id="maniskill-hold",
                    kind="hold",
                    hold_duration_s=0.05,
                )
            )
            evaluation = adapter.evaluate_offline()
            rows.append(
                {
                    "seed": seed,
                    "observation_id": observation.observation_id,
                    "cameras": [camera.camera_id for camera in observation.cameras],
                    "accepted": feedback.accepted,
                    "done": feedback.done,
                    "success": evaluation.physical_success,
                    "failure_reason": evaluation.failure_reason,
                    "sim_time_s": feedback.sim_time_s,
                }
            )
    finally:
        adapter.close()
    payload = {
        "task": "PickCube-v1",
        "seeds": rows,
        "passed": sum(1 for row in rows if row["accepted"]),
        "successes": sum(1 for row in rows if row["success"]),
        "status": "VALIDATED" if all(row["accepted"] for row in rows) else "INCOMPLETE",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
