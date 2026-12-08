#!/usr/bin/env python3
"""Reproduce the ROS 2 Jazzy + MoveIt 2 planning-only dry-run smoke."""

from __future__ import annotations

import json
from pathlib import Path

from bigsmall_harness.envs.moveit_adapter import MoveItDryRunAdapter
from bigsmall_harness.schemas import ActionPayload


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "v14" / "moveit_dryrun.json"
    adapter = MoveItDryRunAdapter(startup_timeout_s=45, plan_action_goals=True)
    try:
        observation = adapter.start_episode(
            task_id="moveit_reachable_dry_run", seed=0, episode_id="v14-moveit-dryrun"
        )
        feedback = adapter.preview_plan(
            ActionPayload(action_id="moveit-plan", kind="skill", skill_name="PLAN")
        )
        payload = {
            "status": "MOVEIT_DRY_RUN_VALIDATED" if feedback.accepted else "INCOMPLETE",
            "accepted": feedback.accepted,
            "error_code": feedback.error_code,
            "message": feedback.message,
            "observation_source": observation.metadata.get("observation_source"),
            "execution_status": "PLANNED_ONLY",
            "point_count": feedback.details.get("point_count"),
            "joint_space_path_length_rad": feedback.details.get("joint_space_path_length_rad"),
            "moveit_error_code": feedback.details.get("moveit_error_code"),
            "sent_to_hardware": feedback.details.get("sent_to_hardware", False),
            "direct_moveit_execute_called": feedback.details.get(
                "direct_moveit_execute_called", False
            ),
            "hardware_motion_observed": feedback.details.get("hardware_motion_observed", False),
        }
    finally:
        adapter.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
