"""Cross-backend ROS 2 Jazzy + MoveIt 2 planning-only safety dry-run adapter (M3)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CapabilitiesSpec,
    ObservationPayload,
    ResourceSpec,
    StepFeedback,
)


class MoveItDryRunAdapter(EnvAdapter):
    """Bridges BIGsmall's ROS 2 Jazzy + MoveIt 2 planning-only dry-run into EnvAdapter.

    Hard safety invariant: sent_to_hardware=False, direct_moveit_execute_called=False,
    hardware_motion_observed=False. Never dispatches trajectories to physical controllers.
    """

    def __init__(
        self,
        *,
        bigsmall_root: str | None = None,
        startup_timeout_s: float = 35.0,
    ) -> None:
        default_sibling = Path(__file__).resolve().parents[4] / "BIGsmall"
        self._bigsmall_root = Path(
            bigsmall_root or os.environ.get("BIGSMALL_SIBLING_ROOT") or str(default_sibling)
        ).resolve()
        self._startup_timeout_s = startup_timeout_s
        self._episode_id = "uninitialized"
        self._task_id = "moveit_reachable_dry_run"
        self._seed = 0
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._last_evidence: dict[str, Any] = {}
        self._planned_ok = False
        self._safety_violation = False

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="ros2_moveit_dry_run",
            benchmark_version="1.0.0-jazzy",
            adapter_version="1.0.0",
            transport="inprocess",
            runtime_profile="ros2_moveit",
            clock_domain="SIM_TIME_V1",
            safety_profile="strict_planning_only",
            resources=ResourceSpec(gpus=0, cpus=2.0, memory_mb=2048, startup_timeout_s=60.0),
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object", "properties": {"kind": {"type": "string"}}},
                observation_channels=("proprio", "planning_scene"),
                supported_action_kinds=("skill", "eef_pose", "hold", "observe", "stop"),
            ),
            tasks=(
                BenchmarkTaskSpec(
                    task_id="moveit_reachable_dry_run",
                    seeds=(0,),
                    instruction=(
                        "Plan collision-free Panda trajectory via MoveIt 2 dry-run "
                        "(no hardware execute)."
                    ),
                    max_steps=6,
                ),
            ),
        )

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        self._task_id = task_id
        self._seed = seed
        self._episode_id = episode_id
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._last_evidence = {}
        self._planned_ok = False
        self._safety_violation = False
        return self.observe()

    def observe(self) -> ObservationPayload:
        ctx = hashlib.sha256(
            f"{self._episode_id}:{self._step_index}:{self._planned_ok}".encode()
        ).hexdigest()[:16]
        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index:04d}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(self._sim_time_s, 6),
            wall_time_s=round(time.monotonic() - self._wall_t0, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=self._sim_time_s),
            context_hash=ctx,
            calibration_version="moveit-panda-urdf-v1",
            available_sensors=("proprio", "planning_scene", "overhead_rgbd"),
            tcp_pose=(0.35, 0.0, 0.45, 0.0, 0.0, 0.0),
            gripper_open=True,
            estop_engaged=self._safety_violation,
            active_effects={
                "moveit_plan_validated": self._planned_ok,
                "sent_to_hardware": False,
            },
            metadata={
                "backend": "ROS2_JAZZY_MOVEIT2",
                "execution_status": self._last_evidence.get("execution_status", "IDLE"),
                "point_count": (
                    self._last_evidence.get("trajectory_summary", {}).get("point_count", 0)
                ),
            },
        )

    def hold(self, duration_s: float) -> StepFeedback:
        self._sim_time_s += max(0.0, float(duration_s))
        self._step_index += 1
        obs = self.observe()
        return StepFeedback(
            accepted=True,
            done=False,
            message=f"moveit dry-run held {duration_s:.3f}s",
            physics_steps=0,
            sim_time_s=obs.sim_time_s,
            observation=obs,
        )

    def _run_moveit_plan_only(self) -> dict[str, Any]:
        env_sh = self._bigsmall_root / "scripts" / "linux" / "env.sh"
        activate_sh = self._bigsmall_root / "scripts" / "phase9" / "activate_ros2_moveit_env.sh"
        dry_run_py = self._bigsmall_root / "scripts" / "phase10" / "run_moveit_dry_run_runtime.py"
        if not dry_run_py.is_file():
            raise FileNotFoundError(f"MoveIt dry-run script missing: {dry_run_py}")

        with tempfile.TemporaryDirectory(prefix="bigsmall-moveit-dryrun-") as tmp:
            out_dir = Path(tmp) / "out"
            cmd_str = (
                f"source {env_sh!s} && source {activate_sh!s} >/dev/null && "
                f"python {dry_run_py!s} --output {out_dir!s} "
                f"--startup-timeout {self._startup_timeout_s}"
            )
            proc = subprocess.run(
                ["bash", "-lc", cmd_str],
                cwd=self._bigsmall_root,
                capture_output=True,
                text=True,
                timeout=self._startup_timeout_s + 45.0,
                check=False,
            )
            evidence_file = out_dir / "moveit_dry_run_evidence.json"
            if evidence_file.is_file():
                data: dict[str, Any] = json.loads(evidence_file.read_text(encoding="utf-8"))
                return data
            raise RuntimeError(
                f"MoveIt dry-run failed (code={proc.returncode}): "
                f"{(proc.stdout + proc.stderr)[-1200:]}"
            )

    def step(self, action: ActionPayload) -> StepFeedback:
        self._step_index += 1
        if action.kind == "hold":
            return self.hold(action.hold_duration_s or 0.1)
        if action.kind in {"observe", "stop"}:
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=(action.kind == "stop"),
                message=action.kind,
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        evidence = self._run_moveit_plan_only()
        self._last_evidence = evidence
        # Hard safety check: reject any unexpected hardware dispatch flag!
        if (
            evidence.get("sent_to_hardware") is not False
            or evidence.get("direct_moveit_execute_called") is not False
            or evidence.get("hardware_motion_observed") is not False
        ):
            self._safety_violation = True
            obs = self.observe()
            return StepFeedback(
                accepted=False,
                done=True,
                error_code="HARDWARE_SAFETY_INVARIANT_VIOLATED",
                message="MoveIt dry-run violated non-hardware invariant",
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                safety_violation=True,
                observation=obs,
            )

        planning_ms = float(evidence.get("trajectory_summary", {}).get("planning_time_ms", 0.0))
        self._sim_time_s += planning_ms / 1000.0
        self._planned_ok = bool(evidence.get("validation_claimed", False))
        obs = self.observe()
        return StepFeedback(
            accepted=self._planned_ok,
            done=self._planned_ok,
            error_code=None if self._planned_ok else "MOVEIT_PLAN_FAILED",
            message=f"moveit_dry_run:{evidence.get('status', 'UNKNOWN')}",
            physics_steps=int(evidence.get("trajectory_summary", {}).get("point_count", 0)),
            sim_time_s=obs.sim_time_s,
            safety_violation=False,
            observation=obs,
            details={
                "sent_to_hardware": False,
                "direct_moveit_execute_called": False,
                "point_count": evidence.get("trajectory_summary", {}).get("point_count", 0),
                "path_length_m": evidence.get("trajectory_summary", {}).get("path_length_m", 0.0),
            },
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        return OfflineEvaluation(
            physical_success=self._planned_ok and not self._safety_violation,
            score=1.0 if (self._planned_ok and not self._safety_violation) else 0.0,
            safety_violation=self._safety_violation,
            failure_reason=None if self._planned_ok else "MOVEIT_DRY_RUN_NOT_VALIDATED",
            native_metrics={
                "planner_backend": "MOVEIT_RUNTIME",
                "sent_to_hardware": False,
                "direct_moveit_execute_called": False,
                "status": self._last_evidence.get("status", "NOT_RUN"),
                "point_count": self._last_evidence.get("trajectory_summary", {}).get(
                    "point_count", 0
                ),
                "planning_time_ms": self._last_evidence.get("trajectory_summary", {}).get(
                    "planning_time_ms", 0
                ),
            },
        )
