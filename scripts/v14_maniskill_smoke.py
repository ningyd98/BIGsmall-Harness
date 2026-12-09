#!/usr/bin/env python3
"""Run three real ManiSkill3 PickCube-v1 seeds through the zero-GT RGB-D PD baseline."""

from __future__ import annotations

import json
from pathlib import Path

from bigsmall_harness.envs.maniskill_adapter import ManiSkillBenchmarkAdapter
from bigsmall_harness.skills.maniskill_rgbd_pd import ManiSkillRGBDPDPolicy


def main() -> int:
    out = Path(__file__).resolve().parents[1] / "results" / "v14" / "maniskill3_3seed.json"
    adapter = ManiSkillBenchmarkAdapter()
    rows = []
    try:
        for seed in (0, 1, 2):
            observation = adapter.start_episode(
                task_id="PickCube-v1", seed=seed, episode_id=f"v14-maniskill-{seed}"
            )
            policy = ManiSkillRGBDPDPolicy()
            policy.reset()
            steps = 0
            accepted = True
            done = False
            while not done and steps < 50:
                action = policy.propose(observation)
                feedback = adapter.step(action)
                steps += 1
                accepted = accepted and feedback.accepted
                done = feedback.done
                if feedback.observation is not None:
                    observation = feedback.observation
            evaluation = adapter.evaluate_offline()
            rows.append(
                {
                    "seed": seed,
                    "policy_type": policy.policy_type,
                    "observation_id": observation.observation_id,
                    "cameras": [camera.camera_id for camera in observation.cameras],
                    "red_pixels_detected": policy.red_pixels,
                    "estimated_cube_xyz_m": (
                        [round(v, 4) for v in policy.cube_est] if policy.cube_est else None
                    ),
                    "steps": steps,
                    "final_stage": policy.stage,
                    "accepted": accepted,
                    "done": done,
                    "success": evaluation.physical_success,
                    "failure_reason": evaluation.failure_reason,
                    "safety_violation": evaluation.safety_violation,
                    "sim_time_s": round(observation.sim_time_s, 3),
                }
            )
    finally:
        adapter.close()
    successes = sum(1 for row in rows if row["success"])
    payload = {
        "task": "PickCube-v1",
        "policy_type": "scripted_rgbd_pd_baseline",
        "note": "Zero-GT deterministic RGB-D + PD baseline (not a VLA policy); validates adapter + SafetyShield end-to-end physical closure.",
        "seeds": rows,
        "passed": sum(1 for row in rows if row["accepted"]),
        "successes": successes,
        "success_rate": round(successes / max(1, len(rows)), 4),
        "safety_violations": sum(1 for row in rows if row["safety_violation"]),
        "status": "VALIDATED" if successes == len(rows) else "INCOMPLETE",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
