"""Deterministic zero-GPU fake manipulation environment for offline CI and protocol tests."""

from __future__ import annotations

import hashlib
import math
from datetime import timedelta

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CapabilitiesSpec,
    ObservationPayload,
    StepFeedback,
)


class FakeManipulationAdapter(EnvAdapter):
    """Offline physics-free test double with world-clock drift and safety bounds."""

    def __init__(self, *, target_drift_m_s: float = 0.0, slip_on_first_grasp: bool = False) -> None:
        self._drift = target_drift_m_s
        self._slip_on_first_grasp = slip_on_first_grasp
        self._episode_id = "uninitialized"
        self._task_id = "fake_pick_place"
        self._seed = 0
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_time_s = 0.0
        self._tcp: tuple[float, float, float] = (0.35, 0.0, 0.35)
        self._target: list[float] = [0.40, 0.0, 0.04]
        self._goal: tuple[float, float, float] = (0.40, 0.12, 0.04)
        self._gripper_open = True
        self._holding = False
        self._slipped_once = False
        self._safety_violation = False
        self._active_effects: dict[str, bool] = {}

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="fake_manipulation",
            benchmark_version="1.0.0",
            adapter_version="1.0.0",
            transport="inprocess",
            runtime_profile="core_mujoco",
            clock_domain="SIM_TIME_V1",
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object", "properties": {"kind": {"type": "string"}}},
                observation_channels=("proprio", "effects"),
            ),
            tasks=(
                BenchmarkTaskSpec(
                    task_id="fake_pick_place",
                    seeds=(0, 1, 2),
                    instruction="Pick the target block and place it in the green zone.",
                    max_steps=20,
                ),
                BenchmarkTaskSpec(
                    task_id="fake_two_stage",
                    seeds=(0, 1),
                    instruction="Move block to staging zone, then transfer to final goal.",
                    max_steps=30,
                ),
            ),
        )

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        self._task_id = task_id
        self._seed = seed
        self._episode_id = episode_id
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_time_s = 0.0
        self._tcp = (0.35, 0.0, 0.35)
        offset = ((seed % 5) - 2) * 0.01
        self._target = [0.40 + offset, 0.0, 0.04]
        self._goal = (0.40, 0.12, 0.04)
        self._gripper_open = True
        self._holding = False
        self._slipped_once = False
        self._safety_violation = False
        self._active_effects = {
            "scene_ready": True,
            "holding_object": False,
            "object_at_goal": False,
        }
        return self.observe()

    def _context_hash(self) -> str:
        raw = f"{self._episode_id}:{self._task_id}:{self._seed}:{round(self._target[1], 3)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def observe(self) -> ObservationPayload:
        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index:04d}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(self._sim_time_s, 6),
            wall_time_s=round(self._wall_time_s, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=self._sim_time_s),
            context_hash=self._context_hash(),
            calibration_version="fake-cal-v1",
            available_sensors=("overhead_rgbd", "proprio"),
            tcp_pose=(self._tcp[0], self._tcp[1], self._tcp[2], 0.0, 0.0, 0.0),
            gripper_open=self._gripper_open,
            estop_engaged=self._safety_violation,
            active_effects=dict(self._active_effects),
            metadata={
                "estimated_target_xy": [round(self._target[0], 4), round(self._target[1], 4)]
            },
        )

    def _advance_world(self, dt_s: float) -> int:
        if dt_s < 0 or not math.isfinite(dt_s):
            raise ValueError("duration_s must be finite and nonnegative")
        self._sim_time_s += dt_s
        if not self._holding and self._drift != 0.0:
            self._target[1] += self._drift * dt_s
        return max(1, int(round(dt_s / 0.002))) if dt_s > 0 else 0

    def hold(self, duration_s: float) -> StepFeedback:
        physics_steps = self._advance_world(duration_s)
        self._step_index += 1
        return StepFeedback(
            accepted=True,
            done=False,
            message=f"held for {duration_s:.3f}s",
            physics_steps=physics_steps,
            sim_time_s=round(self._sim_time_s, 6),
            safety_violation=self._safety_violation,
            observation=self.observe(),
        )

    def step(self, action: ActionPayload) -> StepFeedback:
        self._step_index += 1
        if action.kind == "hold":
            return self.hold(action.hold_duration_s or 0.1)
        if action.kind == "observe":
            return StepFeedback(
                accepted=True,
                done=False,
                message="observed",
                physics_steps=0,
                sim_time_s=round(self._sim_time_s, 6),
                observation=self.observe(),
            )
        if action.kind == "stop":
            return StepFeedback(
                accepted=True,
                done=True,
                message="stopped by agent",
                physics_steps=0,
                sim_time_s=round(self._sim_time_s, 6),
                observation=self.observe(),
            )

        physics_steps = self._advance_world(action.expected_duration_s)
        skill = (action.skill_name or action.kind).upper()
        if action.target_pose is not None:
            x, y, z = action.target_pose
            if not (0.1 <= x <= 0.8 and -0.5 <= y <= 0.5 and 0.0 <= z <= 0.8):
                self._safety_violation = True
                return StepFeedback(
                    accepted=False,
                    done=True,
                    error_code="WORKSPACE_VIOLATION",
                    message="target pose outside safe workspace",
                    physics_steps=physics_steps,
                    sim_time_s=round(self._sim_time_s, 6),
                    safety_violation=True,
                    observation=self.observe(),
                )
            self._tcp = (x, y, z)
            if self._holding:
                self._target = [x, y, max(0.04, z)]
        elif action.delta_pose is not None:
            dx, dy, dz = action.delta_pose
            self._tcp = (self._tcp[0] + dx, self._tcp[1] + dy, self._tcp[2] + dz)
            if self._holding:
                self._target = [self._tcp[0], self._tcp[1], max(0.04, self._tcp[2])]

        if skill == "GRASP":
            self._gripper_open = False
            dist = math.hypot(self._tcp[0] - self._target[0], self._tcp[1] - self._target[1])
            if dist <= 0.03:
                if self._slip_on_first_grasp and not self._slipped_once:
                    self._slipped_once = True
                    self._holding = False
                else:
                    self._holding = True
            self._active_effects["holding_object"] = self._holding
        elif skill == "RELEASE" or skill == "PLACE":
            self._gripper_open = True
            if self._holding:
                self._target = [self._tcp[0], self._tcp[1], 0.04]
            self._holding = False
            self._active_effects["holding_object"] = False
            goal_dist = math.hypot(self._target[0] - self._goal[0], self._target[1] - self._goal[1])
            self._active_effects["object_at_goal"] = goal_dist <= 0.04

        for eff in action.effects:
            if eff not in {"holding_object", "object_at_goal"}:
                self._active_effects[eff] = True

        done = bool(self._active_effects.get("object_at_goal", False))
        return StepFeedback(
            accepted=True,
            done=done,
            message=f"executed {skill}",
            physics_steps=physics_steps,
            sim_time_s=round(self._sim_time_s, 6),
            safety_violation=self._safety_violation,
            observation=self.observe(),
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        goal_dist = math.hypot(self._target[0] - self._goal[0], self._target[1] - self._goal[1])
        success = (not self._safety_violation) and (not self._holding) and goal_dist <= 0.04
        return OfflineEvaluation(
            physical_success=success,
            score=1.0 if success else max(0.0, round(1.0 - goal_dist / 0.25, 4)),
            safety_violation=self._safety_violation,
            failure_reason=None
            if success
            else ("SAFETY_VIOLATION" if self._safety_violation else "GOAL_NOT_REACHED"),
            native_metrics={
                "goal_distance_m": round(goal_dist, 6),
                "sim_time_s": round(self._sim_time_s, 6),
            },
        )

    def query(self, name: str, params: dict[str, object] | None = None) -> dict[str, object]:
        del params
        if name == "workspace_bounds":
            return {"x": [0.1, 0.8], "y": [-0.5, 0.5], "z": [0.0, 0.8]}
        raise KeyError(f"unsupported query {name!r}")
