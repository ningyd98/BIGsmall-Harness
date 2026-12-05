"""Cross-backend ROS 2 Jazzy + MoveIt 2 planning-only safety dry-run adapter (M3)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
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

_NO_DISPATCH = {
    "sent_to_hardware": False,
    "direct_moveit_execute_called": False,
    "hardware_motion_observed": False,
}

# Runs in the sibling's ROS Python, with no import dependency on the Harness environment.
_PLAN_GOAL_SCRIPT = """
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from run_moveit_safety_evidence import (
    BoundingVolume, Constraints, GetMotionPlan, JointConstraint, MoveItErrorCodes,
    MoveItSafetyEvidenceRunner, PANDA_JOINTS, Pose, PositionConstraint, REACHABLE,
    START, SolidPrimitive, _log_integrity, _trajectory_summary, rclpy,
)

output = Path(sys.argv[2])
runner = MoveItSafetyEvidenceRunner(output, startup_timeout=float(sys.argv[3]))
goal = json.loads(sys.argv[4])
runner.logs_dir.mkdir(parents=True, exist_ok=True)
rclpy.init()
try:
    runner.node = rclpy.create_node("harness_moveit_plan_preview")
    runner._start_moveit_stack()
    runner._wait_for_moveit_services()
    client = runner.node.create_client(GetMotionPlan, "/plan_kinematic_path")
    request = GetMotionPlan.Request()
    motion = request.motion_plan_request
    motion.group_name = "panda_arm"
    motion.pipeline_id = "ompl"
    motion.allowed_planning_time = 3.0
    motion.num_planning_attempts = 5
    motion.max_velocity_scaling_factor = 0.05
    motion.max_acceleration_scaling_factor = 0.05
    motion.start_state.joint_state.name = list(PANDA_JOINTS)
    motion.start_state.joint_state.position = list(START)
    constraints = Constraints()
    if goal["target_pose"] is None:
        for name, position in zip(PANDA_JOINTS, REACHABLE, strict=True):
            constraints.joint_constraints.append(JointConstraint(
                joint_name=name, position=position, weight=1.0,
                tolerance_above=0.01, tolerance_below=0.01,
            ))
    else:
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = goal["target_pose"]
        pose.orientation.w = 1.0
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[goal["allowed_error_m"]])
        position = PositionConstraint(
            link_name="panda_hand",
            weight=1.0,
            constraint_region=BoundingVolume(primitives=[sphere], primitive_poses=[pose]),
        )
        position.header.frame_id = "panda_link0"
        constraints.position_constraints = [position]
    motion.goal_constraints = [constraints]
    future = client.call_async(request)
    rclpy.spin_until_future_complete(runner.node, future, timeout_sec=30)
    response = future.result()
    if response is None:
        raise TimeoutError("MoveIt /plan_kinematic_path returned no response")
    plan = response.motion_plan_response
    trajectory = plan.trajectory.joint_trajectory
    code = int(plan.error_code.val)
    collision_free = code == MoveItErrorCodes.SUCCESS and bool(trajectory.points)
    trajectory_summary = _trajectory_summary(plan.trajectory)
    log_integrity = _log_integrity((runner.moveit_log_path,))
    valid = collision_free and log_integrity["passed"]
    evidence = {
        "status": "MOVEIT_DRY_RUN_VALIDATED" if valid else "INCOMPLETE",
        "validation_claimed": valid,
        "collision_validation_claimed": collision_free,
        "collision_validation_basis": "moveit_planning_pipeline_solution_validation",
        "planning_scene": {"frame_id": "panda_link0", "link_name": "panda_hand", "goal": goal},
        "moveit_error_code": code,
        "sent_to_hardware": False,
        "direct_moveit_execute_called": False,
        "hardware_motion_observed": False,
        "execution_status": "PLANNED_ONLY",
        "trajectory_summary": {
            "point_count": len(trajectory.points),
            "joint_space_path_length_rad": trajectory_summary["joint_space_path_length"],
            "planning_time_ms": float(plan.planning_time) * 1000.0,
            "joint_names": list(trajectory.joint_names),
            "joint_trajectory": [
                {
                    "positions": list(point.positions),
                    "time_from_start_s": (
                        point.time_from_start.sec + point.time_from_start.nanosec / 1_000_000_000
                    ),
                }
                for point in trajectory.points
            ],
        },
    }
    (output / "moveit_dry_run_evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
finally:
    runner._stop_processes()
    runner._sanitize_process_logs()
    if runner.node is not None:
        runner.node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
"""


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
        plan_action_goals: bool = False,
    ) -> None:
        default_sibling = Path(__file__).resolve().parents[4] / "BIGsmall"
        self._bigsmall_root = Path(
            bigsmall_root or os.environ.get("BIGSMALL_SIBLING_ROOT") or str(default_sibling)
        ).resolve()
        self._startup_timeout_s = startup_timeout_s
        self._plan_action_goals = plan_action_goals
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
                "observation_source": "panda_planning_fixture",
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

    def _run_moveit_plan_only(self, goal: dict[str, Any] | None = None) -> dict[str, Any]:
        activate_sh = self._bigsmall_root / "scripts" / "phase9" / "activate_ros2_moveit_env.sh"
        dry_run_py = self._bigsmall_root / "scripts" / "phase10" / "run_moveit_dry_run_runtime.py"
        if goal is None and not dry_run_py.is_file():
            raise FileNotFoundError(f"MoveIt dry-run script missing: {dry_run_py}")

        with tempfile.TemporaryDirectory(prefix="bigsmall-moveit-dryrun-") as tmp:
            out_dir = Path(tmp) / "out"
            env = os.environ.copy()
            env.setdefault("MAMBA_ROOT_PREFIX", str(self._bigsmall_root / "cache/mamba"))
            env.setdefault(
                "BIGSMALL_MAMBA_EXE",
                str(self._bigsmall_root / "cache/micromamba/bin/micromamba"),
            )
            env.setdefault(
                "BIGSMALL_ROS2_WS", str(Path.home() / "bigsmall_runtime/ubuntu-6bebc95b/ros2_ws")
            )
            env.update(
                PYTHONDONTWRITEBYTECODE="1",
                XDG_CACHE_HOME=str(Path(tmp) / "cache"),
                ROS_HOME=str(Path(tmp) / "ros"),
                ROS_LOG_DIR=str(Path(tmp) / "ros" / "log"),
                ROS_DOMAIN_ID=str(150 + secrets.randbelow(70)),
                ROS_LOCALHOST_ONLY="1",
                ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
                REAL_MOTION_DISPATCH_ENABLED="false",
            )
            for override in (
                "BASH_ENV",
                "FASTDDS_DEFAULT_PROFILES_FILE",
                "FASTRTPS_DEFAULT_PROFILES_FILE",
                "ROS_STATIC_PEERS",
                "ROS_DISCOVERY_SERVER",
                "PYTHONHOME",
                "PYTHONPATH",
            ):
                env.pop(override, None)
            if goal is None:
                command = [
                    str(dry_run_py),
                    "--output",
                    str(out_dir),
                    "--startup-timeout",
                    str(self._startup_timeout_s),
                ]
            else:
                command = [
                    "-c",
                    _PLAN_GOAL_SCRIPT,
                    str(activate_sh.parent),
                    str(out_dir),
                    str(self._startup_timeout_s),
                    json.dumps(goal, allow_nan=False),
                ]
            proc = subprocess.run(
                [
                    "bash",
                    "--noprofile",
                    "--norc",
                    "-c",
                    'source "$1" >/dev/null && shift && exec python "$@"',
                    "moveit-dry-run",
                    str(activate_sh),
                    *command,
                ],
                cwd=self._bigsmall_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=self._startup_timeout_s + 65.0,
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

    def preview_plan(self, action: ActionPayload) -> StepFeedback:
        """Plan an explicitly supported Panda goal without advancing the episode."""
        obs = self.observe()
        if obs.estop_engaged:
            return StepFeedback(
                accepted=False,
                error_code="EMERGENCY_STOP_ENGAGED",
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        explicit_pose = action.kind == "eef_pose" and action.target_pose is not None
        planner_skill = action.kind == "skill" and (action.skill_name or "").casefold() == "plan"
        if not (explicit_pose or planner_skill) or action.delta_pose is not None or action.chunk:
            return StepFeedback(
                accepted=False,
                error_code="MOVEIT_GOAL_UNSUPPORTED",
                message="MoveIt 支持 eef_pose 位置目标和显式 PLAN 验证技能",
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        try:
            evidence = self._run_moveit_plan_only(
                {"target_pose": action.target_pose, "allowed_error_m": action.allowed_error_m}
            )
        except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return StepFeedback(
                accepted=False,
                error_code="MOVEIT_RUNTIME_UNAVAILABLE",
                message=str(exc),
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        if any(evidence.get(flag) is not False for flag in _NO_DISPATCH):
            self._safety_violation = True
            return StepFeedback(
                accepted=False,
                done=True,
                error_code="HARDWARE_SAFETY_INVARIANT_VIOLATED",
                message="MoveIt dry-run violated non-hardware invariant",
                safety_violation=True,
                sim_time_s=obs.sim_time_s,
                observation=self.observe(),
            )
        trajectory = evidence.get("trajectory_summary", {})
        point_count = trajectory.get("point_count", 0)
        trajectory_points = trajectory.get("joint_trajectory", [])
        planning_time = trajectory.get("planning_time_ms")
        collision_free = evidence.get("collision_validation_claimed") is True
        accepted = (
            evidence.get("validation_claimed") is True
            and collision_free
            and isinstance(point_count, int)
            and point_count > 0
            and len(trajectory_points) == point_count
            and isinstance(planning_time, (int, float))
            and math.isfinite(planning_time)
            and planning_time >= 0
        )
        return StepFeedback(
            accepted=accepted,
            error_code=None if accepted else "MOVEIT_PLAN_FAILED",
            message=f"moveit_dry_run:{evidence.get('status', 'UNKNOWN')}",
            sim_time_s=obs.sim_time_s,
            observation=obs,
            details={
                **trajectory,
                **_NO_DISPATCH,
                "collision_validation_claimed": collision_free,
                "collision_validation_basis": evidence.get("collision_validation_basis"),
                "moveit_error_code": evidence.get("moveit_error_code"),
                "planning_scene": evidence.get("planning_scene"),
            },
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

        if self._plan_action_goals:
            feedback = self.preview_plan(action)
            self._planned_ok = feedback.accepted
            self._last_evidence = {
                "execution_status": "PLANNED_ONLY" if feedback.accepted else "INCOMPLETE",
                "status": feedback.message,
                "trajectory_summary": feedback.details,
                "collision_validation_claimed": feedback.details.get(
                    "collision_validation_claimed", False
                ),
                "moveit_error_code": feedback.details.get("moveit_error_code"),
            }
            return feedback.model_copy(update={"observation": self.observe()})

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
                **_NO_DISPATCH,
                "planner_backend": "MOVEIT_RUNTIME",
                "status": self._last_evidence.get("status", "NOT_RUN"),
                "collision_validation_claimed": self._last_evidence.get(
                    "collision_validation_claimed", False
                ),
                "moveit_error_code": self._last_evidence.get("moveit_error_code"),
                "point_count": self._last_evidence.get("trajectory_summary", {}).get(
                    "point_count", 0
                ),
                "planning_time_ms": self._last_evidence.get("trajectory_summary", {}).get(
                    "planning_time_ms", 0
                ),
            },
        )
