"""Cross-repo adapter running sibling BIGsmall's real MuJoCo EGL Franka environment."""

from __future__ import annotations

import hashlib
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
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


class BigSmallFrankaAdapter(EnvAdapter):
    """Runs inside sibling `../BIGsmall/.venv/bin/python` via SubprocessBenchmarkHost."""

    def __init__(self, *, mujoco_gl: str | None = None, settle_steps: int = 80) -> None:
        if mujoco_gl:
            os.environ["MUJOCO_GL"] = mujoco_gl
        elif "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        self._settle_steps = settle_steps
        self._capture: Any = None
        self._robot: Any = None
        self._scene: Any = None
        self._episode_id = "uninitialized"
        self._task_id = "static_pick_place"
        self._seed = 0
        self._step_index = 0
        self._wall_t0 = time.monotonic()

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
                observation_channels=("overhead_rgbd", "proprio"),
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

        cfg = DatasetConfig(
            dataset_id="bigsmall-harness-franka-v1",
            groups=1,
            seed=seed,
            target_x=(0.34, 0.43),
            target_y=(-0.07, 0.08),
            half_size=(0.032, 0.037),
            camera_height=(1.4, 1.4),
            camera_x=(0.35, 0.35),
            camera_y=(0.0, 0.0),
            camera_fovy=(45.0, 45.0),
            light_intensity=(0.8, 1.0),
            distractor_count=(0, 0),
            depth_noise_m=(0.0,),
            invalid_depth_fractions=(0.0,),
        )
        scene = sample_scene(cfg, seed)
        sim_cfg = SimulatorConfig(
            render_rgb=True, render_depth=True, domain_randomization=False, seed=seed
        )
        capture = MuJoCoCaptureSession(sim_cfg)
        capture.__enter__()
        capture.apply_scene(scene)
        capture._backend.step(steps=self._settle_steps)
        self._capture = capture
        self._scene = scene
        self._robot = MuJoCoSkillRobot(capture._backend)
        return self.observe()

    def observe(self) -> ObservationPayload:
        from cloud_edge_robot_arm.vision.gate_features import measure as measure_online_target

        if self._capture is None or self._robot is None:
            raise RuntimeError("episode not started")
        rgbd = self._capture.capture()
        state = self._robot.get_state()
        measurement = measure_online_target(rgbd)
        ctx = hashlib.sha256(
            f"{self._episode_id}:{rgbd.frame_id}:{measurement.pixels}".encode()
        ).hexdigest()[:16]
        sensor_status: Literal["VALID", "UNKNOWN", "INVALID"] = (
            "VALID" if measurement.center is not None else "UNKNOWN"
        )
        identity_status: Literal["CONFIRMED", "UNKNOWN", "INVALID"] = (
            "CONFIRMED" if sensor_status == "VALID" else "UNKNOWN"
        )
        cam = CameraFramePayload(
            camera_id="overhead_rgbd",
            width=rgbd.width,
            height=rgbd.height,
            rgb_png_base64=rgbd.rgb_png_base64,
            depth_float32_base64=rgbd.depth_float32_base64,
            intrinsics=rgbd.intrinsics,
            camera_to_world=rgbd.camera_to_world,
            calibration_version=rgbd.calibration_version or "mujoco-cal-v1",
        )
        meta: dict[str, Any] = {
            "online_target_pixels": measurement.pixels,
            "online_valid_depth_fraction": round(measurement.valid_fraction, 4),
        }
        if measurement.center is not None:
            meta["online_target_center_m"] = [round(c, 5) for c in measurement.center]
        return ObservationPayload(
            observation_id=rgbd.observation_id,
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(float(rgbd.sim_time_s), 6),
            wall_time_s=round(time.monotonic() - self._wall_t0, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=float(rgbd.sim_time_s)),
            context_hash=ctx,
            calibration_version=rgbd.calibration_version or "mujoco-cal-v1",
            available_sensors=("overhead_rgbd", "proprio"),
            sensor_status=sensor_status,
            identity_status=identity_status,
            tcp_pose=(
                float(state.tcp_pose.x),
                float(state.tcp_pose.y),
                float(state.tcp_pose.z),
                0.0,
                0.0,
                0.0,
            ),
            gripper_open=bool(state.gripper_open),
            estop_engaged=bool(self._capture._backend.estop_engaged),
            cameras=(cam,),
            active_effects={"holding_object": state.holding_object_id is not None},
            metadata=meta,
        )

    def hold(self, duration_s: float) -> StepFeedback:
        if self._capture is None:
            raise RuntimeError("episode not started")
        dt = (
            self._capture._backend._config.physics_dt_s if self._capture._backend._config else 0.002
        )
        steps = max(1, int(round(duration_s / dt))) if duration_s > 0 else 0
        if steps > 0:
            self._capture._backend.step(steps=steps)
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
        from cloud_edge_robot_arm.contracts import Pose

        if self._robot is None:
            raise RuntimeError("episode not started")
        self._step_index += 1
        if action.kind == "hold":
            return self.hold(action.hold_duration_s or 0.1)
        if action.kind == "stop":
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=True,
                message="stopped",
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        skill = (action.skill_name or action.kind).upper()
        target = (
            Pose(x=action.target_pose[0], y=action.target_pose[1], z=action.target_pose[2])
            if action.target_pose
            else None
        )
        if skill == "HOME":
            res = self._robot.home()
        elif skill == "OBSERVE":
            res = self._robot.observe()
        elif skill in {"MOVE_ABOVE", "EEF_POSE"}:
            res = self._robot.move_above("object", resolved_target=target)
        elif skill == "APPROACH":
            res = self._robot.approach("object", resolved_target=target)
        elif skill == "GRASP":
            res = self._robot.grasp("object")
        elif skill == "LIFT":
            res = self._robot.lift(height_m=0.12, resolved_target=target)
        elif skill == "PLACE":
            res = self._robot.place("target_zone", resolved_target=target)
        elif skill == "RELEASE":
            res = self._robot.release()
        else:
            obs = self.observe()
            return StepFeedback(
                accepted=False,
                error_code="UNSUPPORTED_SKILL",
                message=skill,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        obs = self.observe()
        return StepFeedback(
            accepted=bool(res.success),
            done=False,
            error_code=res.error_code,
            message=f"{res.action_type}:{'ok' if res.success else res.error_code}",
            physics_steps=int(res.details.get("physics_steps", 0))
            if isinstance(res.details, dict)
            else 0,
            sim_time_s=obs.sim_time_s,
            safety_violation=obs.estop_engaged,
            observation=obs,
        )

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
