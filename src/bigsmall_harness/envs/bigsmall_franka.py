"""Cross-repo adapter running sibling BIGsmall's real MuJoCo EGL Franka environment."""

from __future__ import annotations

import hashlib
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.envs.mujoco_rgbd import (
    geometric_error_bound_m,
    measure_goal,
    measure_table_surface,
    perturb_depth,
)
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CameraFramePayload,
    CapabilitiesSpec,
    ObservationPayload,
    ResourceSpec,
    StepFeedback,
)

if TYPE_CHECKING:
    from cloud_edge_robot_arm.contracts import Pose

_CAMERA_ID = "overhead_rgbd"
_CALIBRATION_FALLBACK = "mujoco-cal-v1"
_TABLE_SURFACE_MAX_M = 0.035
_WORKSPACE_BOUNDS = {"x": (0.0, 0.72), "y": (-0.53, 0.53), "z": (0.035, 0.65)}
# Match MuJoCoSkillRobot's commanded points and velocity conversion.
_HOME_TARGET = (0.625, 0.0, 0.485)
_MOTION_RADIUS_M = 0.30
_MOTION_JOINT_SPEED_RAD_S = 1.5
_APPROACH_JOINT_SPEED_RAD_S = 0.30
_JOG_TCP_SPEED_M_S = 0.06
_RETREAT_DISTANCE_M = 0.10
_LIFT_HEIGHT_M = 0.12
# The dataset reset places the arm at its horizontal pose with -0.8 rad base yaw.
_RESET_ORIENTATION = (math.cos(-0.4), 0.0, 0.0, math.sin(-0.4))
_HOME_ORIENTATION = (1.0, 0.0, 0.0, 0.0)
_DOWNWARD_ORIENTATION = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
_DOWNWARD_SKILLS = {"APPROACH", "MOVE_ABOVE", "EEF_POSE", "GRASP", "LIFT", "PLACE", "RETREAT"}


def _in_workspace(x: float, y: float, z: float) -> bool:
    return all(
        low <= coord <= high
        for coord, (low, high) in zip((x, y, z), _WORKSPACE_BOUNDS.values(), strict=True)
    )


class BigSmallFrankaAdapter(EnvAdapter):
    """Runs inside sibling `../BIGsmall/.venv/bin/python` via SubprocessBenchmarkHost."""

    def __init__(
        self,
        *,
        mujoco_gl: str | None = None,
        settle_steps: int = 80,
        safety_limits: dict[str, Any] | None = None,
    ) -> None:
        # LIBERO's Python 3.11 worker imports the adapter catalog without constructing MuJoCo.
        from bigsmall_harness.core.safety import SafetyLimits
        from bigsmall_harness.middleware.safety_shield import SafetyShieldMiddleware

        if mujoco_gl:
            os.environ["MUJOCO_GL"] = mujoco_gl
        elif "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        self._settle_steps = settle_steps
        limits = SafetyLimits.model_validate(safety_limits) if safety_limits is not None else None
        self._motion_shield = SafetyShieldMiddleware(limits=limits)
        self._capture: Any = None
        self._robot: Any = None
        self._scene: Any = None
        self._episode_id = "uninitialized"
        self._task_id = "static_pick_place"
        self._seed = 0
        self._step_index = 0
        self._wall_t0 = time.monotonic()
        self._scene_generation = 0
        self._calibration_version = _CALIBRATION_FALLBACK
        self._noise_rng = np.random.default_rng(0)
        self._depth_noise_m = 0.0
        self._invalid_depth_fraction = 0.0
        self._target_dropped = False
        self._grasp_tcp_z: float | None = None
        self._last_place_target_xy: tuple[float, float] | None = None
        self._slip_friction_restore: dict[str, float] = {}
        self._jog_orientation = _RESET_ORIENTATION

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="bigsmall_franka",
            benchmark_version="1.0.0",
            adapter_version="1.0.0",
            transport="subprocess",
            runtime_profile="bigsmall_mujoco",
            clock_domain="SIM_TIME_V1",
            safety_profile="default",
            resources=ResourceSpec(gpus=0, cpus=2.0, memory_mb=2048, startup_timeout_s=60.0),
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object", "properties": {"kind": {"type": "string"}}},
                observation_channels=(_CAMERA_ID, "proprio"),
            ),
            tasks=(
                BenchmarkTaskSpec(
                    task_id="static_pick_place",
                    seeds=(20261201, 20261202, 20261203),
                    instruction="Pick up the colored block and place it in the green target zone.",
                    max_steps=20,
                ),
            ),
        )

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        from cloud_edge_robot_arm.datasets.rgbd.models import DatasetConfig
        from cloud_edge_robot_arm.datasets.rgbd.scene_sampler import sample_scene
        from cloud_edge_robot_arm.simulation.config import SimulatorConfig
        from cloud_edge_robot_arm.simulation.mujoco.skill_robot import MuJoCoSkillRobot
        from cloud_edge_robot_arm.vision.capture import MuJoCoCaptureSession

        self.close()
        sibling = os.environ.get("BIGSMALL_SIBLING_ROOT")
        if sibling and Path(sibling).is_dir():
            os.chdir(sibling)
        self._task_id = task_id
        self._seed = seed
        self._episode_id = episode_id
        self._step_index = 0
        self._wall_t0 = time.monotonic()
        self._scene_generation += 1
        self._noise_rng = np.random.default_rng(seed)
        self._depth_noise_m = 0.0
        self._invalid_depth_fraction = 0.0
        self._target_dropped = False
        self._grasp_tcp_z = None
        self._last_place_target_xy = None
        self._slip_friction_restore.clear()
        self._jog_orientation = _RESET_ORIENTATION

        cfg = DatasetConfig(
            dataset_id="bigsmall-harness-franka-v1",
            groups=1,
            seed=seed,
            target_x=(0.34, 0.43),
            target_y=(-0.07, 0.08),
            half_size=(0.032, 0.037),
            camera_height=(1.4, 1.4),
            # Keep the camera vertical and offset it to see past the wrist.
            camera_x=(0.75, 0.75),
            camera_y=(0.0, 0.0),
            camera_fovy=(45.0, 45.0),
            light_intensity=(0.8, 1.0),
            distractor_count=(0, 0),
            depth_noise_m=(0.0,),
            invalid_depth_fractions=(0.0,),
        )
        scene = sample_scene(cfg, seed)
        sim_cfg = SimulatorConfig(
            render_rgb=True,
            render_depth=True,
            camera_width=320,
            camera_height=240,
            domain_randomization=False,
            seed=seed,
        )
        capture = MuJoCoCaptureSession(sim_cfg)
        capture.__enter__()
        self._capture = capture
        try:
            capture.apply_scene(scene)
            if self._settle_steps > 0:
                capture._backend.step(steps=self._settle_steps)
            self._scene = scene
            self._robot = MuJoCoSkillRobot(capture._backend, cartesian_descents=True)
            return self.observe()
        except BaseException:
            self.close()
            raise

    def observe(self) -> ObservationPayload:
        from cloud_edge_robot_arm.vision.gate_features import measure as measure_online_target

        if self._capture is None or self._robot is None:
            raise RuntimeError("episode not started")
        rgbd = self._capture.capture()
        state = self._robot.get_state()
        if self._depth_noise_m > 0.0 or self._invalid_depth_fraction > 0.0:
            depth = perturb_depth(
                rgbd.depth_float32_base64,
                self._noise_rng,
                self._depth_noise_m,
                self._invalid_depth_fraction,
            )
            rgbd = type(rgbd).model_validate(
                {
                    **rgbd.model_dump(),
                    "depth_float32_base64": depth,
                    "valid_mask_base64": None,
                    "checksum_sha256": "",
                }
            )
        measurement = measure_online_target(rgbd)
        self._calibration_version = rgbd.calibration_version or _CALIBRATION_FALLBACK
        # A fresh frame has its own ID. The gate's context changes on scene
        # replacement or recalibration, while motion is measured across frames.
        ctx = hashlib.sha256(
            f"{self._episode_id}:{self._scene_generation}:{self._calibration_version}".encode()
        ).hexdigest()[:16]
        target = measurement.center if measurement.valid_fraction >= 0.5 else None
        sensor_status: Literal["VALID", "UNKNOWN", "INVALID"] = (
            "VALID" if target is not None else "UNKNOWN"
        )
        identity_status: Literal["CONFIRMED", "UNKNOWN", "INVALID"] = (
            "CONFIRMED" if sensor_status == "VALID" else "UNKNOWN"
        )
        cam = CameraFramePayload(
            camera_id=_CAMERA_ID,
            width=rgbd.width,
            height=rgbd.height,
            rgb_png_base64=rgbd.rgb_png_base64,
            depth_float32_base64=rgbd.depth_float32_base64,
            intrinsics=rgbd.intrinsics,
            camera_to_world=rgbd.camera_to_world,
            calibration_version=self._calibration_version,
        )
        goal_measurement = measure_goal(cam)
        goal = goal_measurement.center
        table_surface = measure_table_surface(cam)
        meta: dict[str, Any] = {
            "online_target_pixels": measurement.pixels,
            "online_valid_depth_fraction": round(measurement.valid_fraction, 4),
            "online_geometric_error_bound_m": round(
                geometric_error_bound_m(
                    measurement.pixels, measurement.valid_fraction, measurement.depth_mad_m
                ),
                6,
            ),
            "online_goal_pixels": goal_measurement.pixels,
            "online_goal_geometric_error_bound_m": round(
                goal_measurement.geometric_error_bound_m, 6
            ),
        }
        if target is not None:
            meta["online_target_center_m"] = [round(c, 5) for c in target]
        if goal is not None:
            meta["online_goal_center_m"] = [round(c, 5) for c in goal]
        if table_surface.center is not None:
            meta["online_table_center_m"] = [round(c, 5) for c in table_surface.center]
        if table_surface.bounds_xy is not None:
            meta["online_table_bounds_xy_m"] = [round(c, 5) for c in table_surface.bounds_xy]
        holding = state.holding_object_id is not None
        tcp = (float(state.tcp_pose.x), float(state.tcp_pose.y), float(state.tcp_pose.z))
        aligned = (
            not holding
            and target is not None
            and math.dist(tcp[:2], target[:2]) <= 0.045
            and -0.035 <= tcp[2] - target[2] <= 0.045
        )
        at_goal = (
            not holding
            and target is not None
            and goal is not None
            and math.dist(target[:2], goal[:2]) <= 0.065
        )
        placed = (
            not holding
            and target is not None
            and math.dist(target[:2], self._last_place_target_xy) <= 0.075
            if self._last_place_target_xy is not None
            else at_goal
        )
        if at_goal or placed:
            self._target_dropped = False
        return ObservationPayload(
            observation_id=rgbd.observation_id,
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(float(rgbd.sim_time_s), 6),
            wall_time_s=round(time.monotonic() - self._wall_t0, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=float(rgbd.sim_time_s)),
            context_hash=ctx,
            calibration_version=self._calibration_version,
            available_sensors=(_CAMERA_ID, "proprio"),
            sensor_status=sensor_status,
            identity_status=identity_status,
            tcp_pose=(*tcp, 0.0, 0.0, 0.0),
            gripper_open=bool(state.gripper_open),
            estop_engaged=bool(state.estop_engaged),
            cameras=(cam,),
            active_effects={
                "holding_object": holding,
                "grasp_aligned": aligned,
                "object_at_goal": at_goal,
                "object_placed": placed,
                "target_dropped": self._target_dropped and not holding,
            },
            metadata=meta,
        )

    def hold(self, duration_s: float) -> StepFeedback:
        if self._capture is None or self._robot is None:
            raise RuntimeError("episode not started")
        backend = self._capture._backend
        dt = backend._config.physics_dt_s
        steps = max(1, int(round(duration_s / dt))) if duration_s > 0 else 0
        if steps:
            was_holding = self._robot.get_state().holding_object_id is not None
            steps = int(backend.step(steps=steps).physics_steps)
            if was_holding and self._robot.get_state().holding_object_id is None:
                self._record_grasp_loss()
        self._step_index += 1
        obs = self.observe()
        return StepFeedback(
            accepted=True,
            done=False,
            message=f"held {duration_s:.3f}s ({steps} steps)",
            physics_steps=steps,
            sim_time_s=obs.sim_time_s,
            safety_violation=obs.estop_engaged,
            observation=obs,
        )

    def step(self, action: ActionPayload) -> StepFeedback:
        if self._capture is None or self._robot is None:
            raise RuntimeError("episode not started")
        if action.kind == "hold":
            return self.hold(0.1 if action.hold_duration_s is None else action.hold_duration_s)
        self._step_index += 1
        if action.kind == "stop":
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=True,
                message="stopped",
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        start_steps = int(self._capture._backend.total_physics_steps)
        skill = (
            action.kind.upper()
            if action.kind in {"observe", "directional_delta"}
            else (action.skill_name or action.kind).upper()
        )
        target = None
        error = self._safety_error(action)
        compound = False
        if error is None and action.target_pose is not None:
            from cloud_edge_robot_arm.contracts import Pose

            x, y, z = action.target_pose
            if all(math.isfinite(coord) for coord in (x, y, z)):
                target = Pose(x=x, y=y, z=z)
            else:
                error = "INVALID_MOTION_REQUEST"
        if error is None:
            error, compound = self._execute_skill(action, skill, target)
        if error is None and skill == "HOME":
            self._jog_orientation = _HOME_ORIENTATION
        elif error is None and skill in _DOWNWARD_SKILLS:
            closed_only = (
                skill == "GRASP"
                and not action.params.get("lift", True)
                and action.params.get("reapproach") is not True
            )
            if not closed_only:
                self._jog_orientation = _DOWNWARD_ORIENTATION
        obs = self.observe()
        physics_steps = int(self._capture._backend.total_physics_steps) - start_steps
        return StepFeedback(
            accepted=error is None,
            error_code=error,
            message=f"已执行 {skill}" if error is None else f"未能执行 {skill}（{error}）",
            physics_steps=physics_steps,
            sim_time_s=obs.sim_time_s,
            safety_violation=obs.estop_engaged or bool(self._robot.get_state().collision_detected),
            observation=obs,
            details={"compound_motion": True} if compound and physics_steps > 0 else {},
        )

    def _safety_error(self, action: ActionPayload) -> str | None:
        from bigsmall_harness.middleware.base import ActionContext

        state = self._robot.get_state()
        tcp = state.tcp_pose
        sim_time_s = float(self._capture._backend.get_sim_time())
        observation = ObservationPayload(
            observation_id=f"proprio-{self._step_index}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=sim_time_s,
            wall_time_s=time.monotonic() - self._wall_t0,
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=sim_time_s),
            context_hash="mujoco-proprio",
            available_sensors=("proprio",),
            tcp_pose=(tcp.x, tcp.y, tcp.z, 0, 0, 0),
            gripper_open=state.gripper_open,
            estop_engaged=state.estop_engaged,
        )
        decision = self._motion_shield.before_action(
            ActionContext(self._episode_id, self._task_id, observation, action)
        )
        return decision.reasons[0] if decision.outcome != "ALLOW" else None

    def _check_targets(self, *targets: tuple[tuple[float, float, float], float]) -> str | None:
        return self._safety_error(
            ActionPayload(
                action_id="mujoco-motion",
                kind="action_chunk",
                chunk=tuple(
                    {
                        "target_pose": xyz,
                        "joint_velocity": joint_speed,
                        "tcp_velocity": joint_speed * _MOTION_RADIUS_M,
                    }
                    for xyz, joint_speed in targets
                ),
            )
        )

    @staticmethod
    def _xyz(pose: Pose) -> tuple[float, float, float]:
        return (float(pose.x), float(pose.y), float(pose.z))

    def _execute_skill(
        self, action: ActionPayload, skill: str, target: Pose | None
    ) -> tuple[str | None, bool]:
        robot = self._robot
        if skill == "DIRECTIONAL_DELTA":
            return self._jog(action), bool(
                action.params.get("gripper") and any(action.delta_pose or ())
            )
        if skill == "APPROACH":
            return self._approach(target), True
        if skill == "GRASP":
            return self._grasp(action, target)
        if skill == "PLACE":
            return self._place(action, target)
        if skill == "OBSERVE":
            result = robot.observe()
        elif skill == "HOME":
            error = self._check_targets((_HOME_TARGET, _MOTION_JOINT_SPEED_RAD_S))
            if error is not None:
                return error, False
            result = robot.home()
        elif skill in {"MOVE_ABOVE", "EEF_POSE"}:
            if target is not None:
                error = self._check_targets((self._xyz(target), _MOTION_JOINT_SPEED_RAD_S))
                if error is not None:
                    return error, False
            result = robot.move_above("object", resolved_target=target)
        elif skill == "LIFT":
            return self._lift(target), False
        elif skill == "RELEASE":
            result = robot.release()
        elif skill == "RETREAT":
            return self._retreat(target), False
        else:
            return "UNSUPPORTED_SKILL", False
        return self._motion_error(result), False

    @staticmethod
    def _motion_error(result: Any) -> str | None:
        if result.success:
            return None
        return str(result.error_code or "MOTION_FAILED")

    def _approach(self, target: Pose | None) -> str | None:
        from cloud_edge_robot_arm.contracts import Pose

        if target is None:
            return "TARGET_NOT_RESOLVED"
        hover_z = max(0.16, target.z + 0.10)
        if not _in_workspace(target.x, target.y, target.z) or hover_z > _WORKSPACE_BOUNDS["z"][1]:
            return "WORKSPACE_LIMIT"
        state = self._robot.get_state()
        tcp = state.tcp_pose
        hover = Pose(x=target.x, y=target.y, z=hover_z)
        retreat = None
        path: list[tuple[tuple[float, float, float], float]] = []
        if tcp.z < 0.12 and math.hypot(tcp.x - target.x, tcp.y - target.y) > 0.02:
            retreat = Pose(x=tcp.x, y=tcp.y, z=tcp.z + _RETREAT_DISTANCE_M)
            path.append((self._xyz(retreat), _MOTION_JOINT_SPEED_RAD_S))
        path.extend(
            (
                (self._xyz(hover), _MOTION_JOINT_SPEED_RAD_S),
                (self._xyz(target), _APPROACH_JOINT_SPEED_RAD_S),
            )
        )
        error = self._check_targets(*path)
        if error is not None:
            return error
        if state.holding_object_id is None and not state.gripper_open:
            error = self._motion_error(self._robot.release())
            if error is not None:
                return error
        if retreat is not None:
            error = self._motion_error(self._robot.retreat(resolved_target=retreat))
            if error is not None:
                return error
        error = self._motion_error(self._robot.move_above("object", resolved_target=hover))
        if error is not None:
            return error
        return self._motion_error(self._robot.approach("object", resolved_target=target))

    def _grasp(self, action: ActionPayload, target: Pose | None) -> tuple[str | None, bool]:
        compound = action.params.get("reapproach") is True
        lift = bool(action.params.get("lift", True))
        if compound and target is None:
            return "TARGET_NOT_RESOLVED", False
        if lift:
            tcp = target if compound and target is not None else self._robot.get_state().tcp_pose
            lift_xyz = (float(tcp.x), float(tcp.y), float(tcp.z) + _LIFT_HEIGHT_M)
            error = self._check_targets((lift_xyz, _MOTION_JOINT_SPEED_RAD_S))
            if error is not None:
                return error, False
        if compound:
            error = self._approach(target)
            if error is not None:
                return error, compound
        state = self._robot.get_state()
        if state.holding_object_id is None and not state.gripper_open:
            error = self._motion_error(self._robot.release())
            if error is not None:
                return error, compound
            compound = True
        error = self._motion_error(self._robot.grasp("object"))
        if error is not None:
            return error, compound
        self._grasp_tcp_z = float(self._robot.get_state().tcp_pose.z)
        self._last_place_target_xy = None
        self._target_dropped = False
        if lift:
            return self._lift(), True
        return None, compound

    def _lift(self, target: Pose | None = None) -> str | None:
        from cloud_edge_robot_arm.contracts import Pose

        before = self._robot.get_state()
        was_holding = before.holding_object_id is not None
        if target is None:
            tcp = before.tcp_pose
            target = Pose(x=tcp.x, y=tcp.y, z=tcp.z + _LIFT_HEIGHT_M)
        error = self._check_targets((self._xyz(target), _MOTION_JOINT_SPEED_RAD_S))
        if error is not None:
            return error
        error = self._motion_error(
            self._robot.lift(height_m=_LIFT_HEIGHT_M, resolved_target=target)
        )
        state = self._robot.get_state()
        if was_holding and state.holding_object_id is None and not state.estop_engaged:
            self._record_grasp_loss()
            self._clear_drop_view(state.tcp_pose)
            return "GRASP_SLIP"
        return error

    def _clear_drop_view(self, tcp: Pose) -> None:
        # Clear the camera's view from the elevated pose left by the failed lift.
        if tcp.z < 0.14:
            return
        from cloud_edge_robot_arm.contracts import Pose

        y_low, y_high = _WORKSPACE_BOUNDS["y"]
        y_offset = 0.16 if tcp.y > 0.15 else -0.16
        view_pose = Pose(x=tcp.x, y=max(y_low, min(y_high, tcp.y + y_offset)), z=tcp.z)
        if self._check_targets((self._xyz(view_pose), _MOTION_JOINT_SPEED_RAD_S)) is not None:
            return
        result = self._robot.move_above("object", resolved_target=view_pose)
        if result.success:
            self._jog_orientation = _DOWNWARD_ORIENTATION

    def _place(self, action: ActionPayload, target: Pose | None) -> tuple[str | None, bool]:
        from cloud_edge_robot_arm.contracts import Pose

        if target is None:
            return "TARGET_NOT_RESOLVED", False
        surface_target = target.z <= _TABLE_SURFACE_MAX_M
        # Preserve the benchmark's explicit TCP PLACE followed by separate RELEASE.
        release = action.params.get("release", surface_target or action.kind == "skill")
        if not release:
            error = self._check_targets((self._xyz(target), _MOTION_JOINT_SPEED_RAD_S))
            if error is not None:
                return error, False
            return self._motion_error(
                self._robot.place("target_zone", resolved_target=target)
            ), False
        current = self._robot.get_state()
        if surface_target:
            if self._grasp_tcp_z is None:
                return "NO_GRASP_CONTACT", False
            target = Pose(x=target.x, y=target.y, z=self._grasp_tcp_z + target.z + 0.004)
        hover = Pose(x=target.x, y=target.y, z=max(current.tcp_pose.z, target.z + 0.10, 0.16))
        if not _in_workspace(target.x, target.y, target.z) or hover.z > _WORKSPACE_BOUNDS["z"][1]:
            return "WORKSPACE_LIMIT", False
        retreat = Pose(x=target.x, y=target.y, z=target.z + _RETREAT_DISTANCE_M)
        error = self._check_targets(
            (self._xyz(hover), _MOTION_JOINT_SPEED_RAD_S),
            (self._xyz(target), _MOTION_JOINT_SPEED_RAD_S),
            (self._xyz(retreat), _MOTION_JOINT_SPEED_RAD_S),
        )
        if error is not None:
            return error, False
        error = self._motion_error(self._robot.move_to_region("target_zone", resolved_target=hover))
        if error is None:
            error = self._motion_error(self._robot.place("target_zone", resolved_target=target))
        if error is not None:
            if error == "GRASP_LOST":
                self._record_grasp_loss()
            return error, True
        error = self._motion_error(self._robot.release())
        if error is not None:
            return error, True
        self._last_place_target_xy = (float(target.x), float(target.y))
        self._grasp_tcp_z = None
        return self._retreat(retreat), True

    def _retreat(self, target: Pose | None) -> str | None:
        from cloud_edge_robot_arm.contracts import Pose

        if target is None:
            tcp = self._robot.get_state().tcp_pose
            target = Pose(x=tcp.x, y=tcp.y, z=tcp.z + _RETREAT_DISTANCE_M)
        error = self._check_targets((self._xyz(target), _MOTION_JOINT_SPEED_RAD_S))
        if error is not None:
            return error
        return self._motion_error(self._robot.retreat(resolved_target=target))

    def _jog(self, action: ActionPayload) -> str | None:
        from cloud_edge_robot_arm.contracts import Pose

        state = self._robot.get_state()
        if state.estop_engaged:
            return "EMERGENCY_STOP"
        gripper = action.params.get("gripper")
        if gripper not in (None, 0, -1, 1, "open", "close"):
            return "INVALID_GRIPPER_COMMAND"
        delta = action.delta_pose or (0.0, 0.0, 0.0)
        if any(delta):
            tcp = state.tcp_pose
            xyz = (tcp.x + delta[0], tcp.y + delta[1], tcp.z + delta[2])
            if not _in_workspace(*xyz):
                return "WORKSPACE_LIMIT"
            error = self._check_targets((xyz, _JOG_TCP_SPEED_M_S / _MOTION_RADIUS_M))
            if error is not None:
                return error
            # Keep the last commanded attitude. The sibling Pose publishes xyz only.
            result = self._robot._move(
                "DIRECTIONAL_DELTA",
                Pose(x=xyz[0], y=xyz[1], z=xyz[2]),
                timeout_ms=None,
                tcp_velocity=_JOG_TCP_SPEED_M_S,
                acceleration=None,
                orientation=self._jog_orientation,
            )
            error = self._motion_error(result)
            if error is not None:
                return error
        if gripper in (-1, "open"):
            return self._motion_error(self._robot.release())
        if gripper in (1, "close"):
            result = self._robot.grasp("object")
            state = self._robot.get_state()
            if result.success:
                self._grasp_tcp_z = float(state.tcp_pose.z)
                self._target_dropped = False
            if result.error_code == "NO_GRASP_CONTACT" and not state.gripper_open:
                return None
            return self._motion_error(result)
        return None

    def _record_grasp_loss(self) -> None:
        self._target_dropped = True
        self._grasp_tcp_z = None
        # Restore the one-shot disturbance in the physics layer after measured loss.
        for geom, friction in self._slip_friction_restore.items():
            self._capture._backend._set_geom_friction(geom, friction)
        self._slip_friction_restore.clear()

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        if name == "workspace_info":
            return {
                "cameras": [_CAMERA_ID],
                "calibration_version": self._calibration_version,
                "workspace_bounds": {
                    axis: list(bounds) for axis, bounds in _WORKSPACE_BOUNDS.items()
                },
            }
        if name == "workspace_bounds":
            return {axis: list(bounds) for axis, bounds in _WORKSPACE_BOUNDS.items()}
        if name == "reset_scene":
            if self._capture is None:
                raise RuntimeError("尚未启动仿真回合")
            seed = params.get("seed")
            if seed is None:
                seed = self._seed + 1
            if type(seed) is not int or seed < 0:
                raise ValueError("场景种子必须是非负整数")
            observation = self.start_episode(
                task_id=self._task_id, seed=seed, episode_id=self._episode_id
            )
            return {"observation": observation.model_dump(mode="json")}
        if name == "inject_fault":
            return self._inject_fault(params)
        return super().query(name, params)

    @staticmethod
    def _fault_number(parameters: dict[str, Any], key: str, default: float | None = None) -> float:
        value = parameters.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} 必须是有限数值")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"{key} 必须是有限数值") from exc
        if not math.isfinite(number):
            raise ValueError(f"{key} 必须是有限数值")
        return number

    def _inject_fault(self, params: dict[str, Any]) -> dict[str, Any]:
        from cloud_edge_robot_arm.simulation.models import PhysicalFaultType

        if self._capture is None:
            raise RuntimeError("尚未启动仿真回合")
        fault_type = params.get("fault_type")
        parameters = params.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("故障参数必须是对象")
        if fault_type == "CAMERA_NOISE":
            noise = self._fault_number(parameters, "depth_noise_m", 0.0)
            invalid = self._fault_number(parameters, "invalid_depth_fraction", 0.0)
            if not 0 <= noise <= 0.05 or not 0 <= invalid <= 0.85:
                raise ValueError("深度噪声需在 0–0.05 米之间，丢点比例需在 0–0.85 之间")
            self._depth_noise_m = noise
            self._invalid_depth_fraction = invalid
        elif fault_type == "CLEAR_CAMERA_NOISE":
            self._depth_noise_m = 0.0
            self._invalid_depth_fraction = 0.0
        elif fault_type in (
            "TARGET_MOTION",
            "OBJECT_SLIP",
            "FRICTION_VARIATION",
            "PAYLOAD_MASS_VARIATION",
            "EMERGENCY_STOP",
        ):
            self._inject_physical_fault(PhysicalFaultType(fault_type), parameters)
        else:
            raise ValueError("不支持此仿真故障")
        return {"applied": True, "fault_type": fault_type}

    def _inject_physical_fault(self, fault_type: Any, parameters: dict[str, Any]) -> None:
        from cloud_edge_robot_arm.simulation.models import PhysicalFault

        backend = self._capture._backend
        if fault_type == "TARGET_MOTION":
            speed = self._fault_number(parameters, "speed_m_s")
            direction = self._fault_number(parameters, "direction_y", 1.0)
            duration = self._fault_number(parameters, "duration_s", 5.0)
            if not 0 <= speed <= 0.04 or direction not in (-1, 1) or duration <= 0:
                raise ValueError("推动速度需在 0–0.04 米/秒之间，方向为 ±1，时长需大于零")
        elif fault_type == "FRICTION_VARIATION":
            if self._fault_number(parameters, "friction_coefficient", 0.2) < 0:
                raise ValueError("摩擦系数不得为负")
        elif fault_type == "PAYLOAD_MASS_VARIATION":
            if self._fault_number(parameters, "object_mass_kg", 0.25) <= 0:
                raise ValueError("负载质量必须大于零")
        if fault_type == "OBJECT_SLIP":
            for geom in ("object_geom", "left_finger_geom", "right_finger_geom"):
                self._slip_friction_restore.setdefault(
                    geom, float(backend._model.geom(geom).friction[0])
                )
        backend.inject_fault(PhysicalFault(fault_type, parameters))
        if fault_type == "OBJECT_SLIP":
            # MuJoCo takes the larger friction at equal contact priority, so the
            # native object friction alone cannot overcome these gripper pads.
            for finger in ("left_finger_geom", "right_finger_geom"):
                backend._set_geom_friction(finger, 0.05)

    def evaluate_offline(self) -> OfflineEvaluation:
        if self._capture is None or self._robot is None:
            raise RuntimeError("episode not started")
        b = self._capture._backend
        obj_xyz = b._data.xpos[b._model.body("object").id]
        dest = (self._scene.scene_parameters.get("destination") or {}).get("position", [0.20, 0.25])
        dist = math.hypot(float(obj_xyz[0]) - float(dest[0]), float(obj_xyz[1]) - float(dest[1]))
        placed = (
            (not b.estop_engaged)
            and (self._robot.get_state().holding_object_id is None)
            and dist <= 0.06
        )
        return OfflineEvaluation(
            physical_success=placed,
            score=1.0 if placed else max(0.0, round(1.0 - dist / 0.35, 4)),
            safety_violation=bool(b.estop_engaged),
            failure_reason=None if placed else "OBJECT_NOT_IN_GOAL",
            native_metrics={
                "goal_distance_m": round(dist, 5),
                "sim_time_s": round(float(b._data.time), 5),
            },
        )

    def close(self) -> None:
        if self._capture is not None:
            try:
                self._capture.__exit__(None, None, None)
            finally:
                self._capture = None
                self._robot = None
                self._scene = None
