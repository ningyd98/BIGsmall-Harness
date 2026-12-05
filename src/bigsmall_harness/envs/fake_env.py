"""Deterministic zero-GPU fake manipulation environment for offline CI and protocol tests."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from datetime import timedelta
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.core.sim_faults import (
    SimulationFaultUpdate,
    SimulationReset,
)
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.perception.pipeline import SYNTHETIC_TABLETOP_CALIBRATION, TABLETOP_MARKERS
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CameraFramePayload,
    CapabilitiesSpec,
    ObservationPayload,
    StepFeedback,
)


class FakeManipulationAdapter(EnvAdapter):
    """Offline physics-free test double with world-clock drift and safety bounds."""

    def __init__(
        self,
        *,
        target_drift_m_s: float = 0.0,
        slip_on_first_grasp: bool = False,
        render_camera: bool = False,
        tabletop_workstation: bool = False,
        shift_once_before_grasp_m: float = 0.0,
    ) -> None:
        if not math.isfinite(shift_once_before_grasp_m) or abs(shift_once_before_grasp_m) > 0.25:
            raise ValueError("shift_once_before_grasp_m must be finite and within ±0.25 m")
        if shift_once_before_grasp_m and not tabletop_workstation:
            raise ValueError("shift_once_before_grasp_m requires tabletop_workstation")
        self._drift = target_drift_m_s
        self._slip_on_first_grasp = slip_on_first_grasp
        self._render_camera = render_camera
        self._tabletop = tabletop_workstation
        self._shift_m = shift_once_before_grasp_m
        self._shift_armed = False
        self._shifted_once = False
        self._episode_id = "uninitialized"
        self._task_id = "fake_pick_place"
        self._seed = 0
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_time_s = 0.0
        self._tcp: tuple[float, float, float] = (0.35, 0.0, 0.35)
        self._target: list[float] = [0.40, 0.0, 0.04]
        self._goal: tuple[float, float, float] = (0.40, 0.12, 0.04)
        self._container_handle: tuple[float, float, float] = (0.50, -0.17, 0.10)
        self._container_open = False
        self._finger_opening_m = 0.08
        self._gripper_open = True
        self._holding = False
        self._slipped_once = False
        self._safety_violation = False
        self._active_effects: dict[str, bool] = {}
        self._last_place_target_xy: tuple[float, float] | None = None
        self._reset_faults()

    def _reset_faults(self) -> None:
        self._motion_speed = 0.0
        self._motion_until_s = 0.0
        self._force_slip = False
        self._friction = 0.6
        self._object_mass = 0.1
        self._depth_noise_m = 0.0
        self._invalid_depth_fraction = 0.0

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
        self._container_open = False
        self._finger_opening_m = 0.08
        self._shift_armed = False
        self._shifted_once = False
        self._reset_faults()
        self._last_place_target_xy = None
        self._active_effects = {
            "scene_ready": True,
            "holding_object": False,
            "object_at_goal": False,
            "object_placed": False,
        }
        return self.observe()

    def _context_hash(self) -> str:
        raw = f"{self._episode_id}:{self._task_id}:{self._seed}:{round(self._target[1], 3)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def observe(self) -> ObservationPayload:
        if self._tabletop:
            return self._observe_tabletop()
        observation = self._observation(
            context_hash=self._context_hash(), calibration_version="fake-cal-v1"
        ).model_copy(
            update={
                "active_effects": dict(self._active_effects),
                "metadata": {
                    "estimated_target_xy": [round(self._target[0], 4), round(self._target[1], 4)]
                },
            }
        )
        if self._render_camera:
            observation = observation.model_copy(
                update={"cameras": (self._degrade_depth(self._render_overhead(observation)),)}
            )
        return observation

    def _observation(self, *, context_hash: str, calibration_version: str) -> ObservationPayload:
        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index:04d}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(self._sim_time_s, 6),
            wall_time_s=round(self._wall_time_s, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=self._sim_time_s),
            context_hash=context_hash,
            calibration_version=calibration_version,
            available_sensors=("overhead_rgbd", "proprio"),
            tcp_pose=(self._tcp[0], self._tcp[1], self._tcp[2], 0.0, 0.0, 0.0),
            gripper_open=self._gripper_open,
            estop_engaged=self._safety_violation,
        )

    def _observe_tabletop(self) -> ObservationPayload:
        frame = None
        if self._render_camera:
            frame = self._render_tabletop(
                (self._target[0], self._target[1], self._target[2]),
                self._goal,
                self._container_handle,
                self._container_open,
                self._tcp,
            )
            frame = self._degrade_depth(frame)
        digest = hashlib.sha256(f"{self._episode_id}:{self._tcp}:{self._finger_opening_m}".encode())
        if frame is not None:
            assert frame.rgb_png_base64 is not None and frame.depth_float32_base64 is not None
            digest.update(frame.rgb_png_base64.encode())
            digest.update(frame.depth_float32_base64.encode())
        return self._observation(
            context_hash=digest.hexdigest()[:16], calibration_version=SYNTHETIC_TABLETOP_CALIBRATION
        ).model_copy(
            update={
                "available_sensors": (("overhead_rgbd",) if frame is not None else ())
                + ("proprio", "gripper_encoder"),
                "cameras": (frame,) if frame is not None else (),
                "metadata": {
                    "gripper_opening_m": self._finger_opening_m,
                    **(
                        {"commanded_place_target_xy_m": list(self._last_place_target_xy)}
                        if self._last_place_target_xy is not None
                        else {}
                    ),
                },
            }
        )

    @staticmethod
    @lru_cache(maxsize=8)
    def _render_tabletop(
        target: tuple[float, float, float],
        goal: tuple[float, float, float],
        handle: tuple[float, float, float],
        container_open: bool,
        tcp: tuple[float, float, float],
    ) -> CameraFramePayload:
        width, height = 352, 432
        sx, sy, cx, cy = 400.0, 400.0, -4.0, 216.0
        camera_height = 1.0
        image = Image.new("RGB", (width, height), "#23303d")
        draw = ImageDraw.Draw(image)

        def project(position: tuple[float, float, float]) -> tuple[int, int]:
            return round(sx * position[0] + cx), round(cy - sy * position[1])

        for x in range(16, width, 40):
            draw.line((x, 0, x, height), fill="#354454")
        for y in range(16, height, 40):
            draw.line((0, y, width, y), fill="#354454")
        x, y = project(tcp)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), outline="#73d9df", width=2)

        markers = (
            ("goal", goal, 9, True),
            ("container_open" if container_open else "container_closed", handle, 4, False),
            ("target", target, 4, False),
        )
        for name, position, radius, hollow in markers:
            x, y = project(position)
            color = TABLETOP_MARKERS[name]
            draw.rectangle(
                (x - radius, y - radius, x + radius, y + radius),
                fill=None if hollow else color,
                outline=color,
                width=2,
            )

        rgb = np.asarray(image)
        depth = np.full((height, width), camera_height, dtype="<f4")
        for name, position, _, _ in markers:
            visible = np.all(rgb == TABLETOP_MARKERS[name], axis=2)
            depth[visible] = round(camera_height - position[2], 3)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        return CameraFramePayload(
            camera_id="overhead_rgbd",
            width=width,
            height=height,
            rgb_png_base64=base64.b64encode(encoded.getvalue()).decode("ascii"),
            depth_float32_base64=base64.b64encode(depth.tobytes()).decode("ascii"),
            intrinsics=(sx, sy, cx, cy),
            camera_to_world=(1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, camera_height, 0, 0, 0, 1),
            calibration_version=SYNTHETIC_TABLETOP_CALIBRATION,
        )

    @staticmethod
    def _render_overhead(observation: ObservationPayload) -> CameraFramePayload:
        width, height = 640, 400
        image = Image.new("RGB", (width, height), "#111923")
        draw = ImageDraw.Draw(image)
        draw.rectangle((26, 26, 613, 374), fill="#23303d", outline="#506275", width=2)
        for x in range(44, 613, 40):
            draw.line((x, 27, x, 373), fill="#354454")
        for y in range(40, 374, 40):
            draw.line((27, y, 612, y), fill="#354454")

        def project(x: float, y: float) -> tuple[int, int]:
            return round(26 + (x - 0.1) * 587 / 0.7), round(200 - y * 348)

        tx, ty = project(*observation.metadata["estimated_target_xy"])
        draw.rectangle((tx - 12, ty - 12, tx + 12, ty + 12), fill="#eeb763", outline="#ffe3ab")
        x, y = project(*observation.tcp_pose[:2])
        draw.ellipse((x - 14, y - 14, x + 14, y + 14), outline="#73d9df", width=3)
        draw.line((x - 6, y, x + 6, y), fill="#73d9df", width=2)
        draw.line((x, y - 6, x, y + 6), fill="#73d9df", width=2)
        spacing = 9 if observation.gripper_open else 4
        for offset in (-spacing, spacing):
            draw.line((x + offset, y + 15, x + offset, y + 22), fill="#73d9df", width=2)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        return CameraFramePayload(
            camera_id="overhead_rgbd",
            width=width,
            height=height,
            rgb_png_base64=base64.b64encode(encoded.getvalue()).decode("ascii"),
            depth_float32_base64=base64.b64encode(
                np.full((height, width), 0.6, dtype="<f4").tobytes()
            ).decode("ascii"),
            calibration_version=observation.calibration_version,
        )

    def _degrade_depth(self, frame: CameraFramePayload) -> CameraFramePayload:
        if frame.depth_float32_base64 is None or not (
            self._depth_noise_m or self._invalid_depth_fraction
        ):
            return frame
        depth = np.frombuffer(base64.b64decode(frame.depth_float32_base64), dtype="<f4").copy()
        random = np.random.default_rng(self._seed ^ self._step_index)
        if self._depth_noise_m:
            depth += random.normal(scale=self._depth_noise_m, size=depth.size)
        if self._invalid_depth_fraction:
            depth[random.random(depth.size) < self._invalid_depth_fraction] = 0.0
        return frame.model_copy(
            update={"depth_float32_base64": base64.b64encode(depth.tobytes()).decode("ascii")}
        )

    def _advance_world(self, dt_s: float) -> int:
        if dt_s < 0 or not math.isfinite(dt_s):
            raise ValueError("duration_s must be finite and nonnegative")
        if dt_s and self._holding and self._force_slip:
            self._force_slip = False
            self._holding = False
            self._target[2] = 0.04
            self._finger_opening_m = 0.004
            self._active_effects["holding_object"] = False
        if not self._holding:
            active_dt = max(0.0, min(dt_s, self._motion_until_s - self._sim_time_s))
            self._target[1] += self._drift * dt_s + self._motion_speed * active_dt
        self._sim_time_s += dt_s
        return max(1, int(round(dt_s / 0.002))) if dt_s > 0 else 0

    def hold(self, duration_s: float) -> StepFeedback:
        physics_steps = self._advance_world(duration_s)
        if self._shift_armed and duration_s > 0:
            self._target[1] += self._shift_m
            self._shift_armed = False
            self._shifted_once = True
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
            dist = (
                math.dist(self._tcp, self._target)
                if self._tabletop
                else math.hypot(self._tcp[0] - self._target[0], self._tcp[1] - self._target[1])
            )
            if dist <= 0.03:
                # 测试替身使用摩擦与重量对应的简化持物判定。
                if self._force_slip or self._object_mass > 0.25 * self._friction / 0.6:
                    self._force_slip = False
                    self._holding = False
                elif self._slip_on_first_grasp and not self._slipped_once:
                    self._slipped_once = True
                    self._holding = False
                else:
                    self._holding = True
            self._finger_opening_m = 0.035 if self._holding else 0.004
            self._active_effects["holding_object"] = self._holding
            if self._holding:
                self._last_place_target_xy = None
                self._active_effects["object_placed"] = False
        elif skill == "RELEASE" or skill == "PLACE":
            self._gripper_open = True
            self._finger_opening_m = 0.08
            if self._holding:
                self._target = [self._tcp[0], self._tcp[1], 0.04]
                self._last_place_target_xy = (float(self._tcp[0]), float(self._tcp[1]))
            self._holding = False
            self._active_effects["holding_object"] = False
            goal_dist = math.hypot(self._target[0] - self._goal[0], self._target[1] - self._goal[1])
            self._active_effects["object_at_goal"] = goal_dist <= 0.04
            if self._last_place_target_xy is not None:
                place_dist = math.hypot(
                    self._target[0] - self._last_place_target_xy[0],
                    self._target[1] - self._last_place_target_xy[1],
                )
                self._active_effects["object_placed"] = place_dist <= 0.04
            else:
                self._active_effects["object_placed"] = goal_dist <= 0.04
        elif self._tabletop and skill == "OPEN_CONTAINER":
            if not self._holding and math.dist(self._container_handle, self._tcp) <= 0.02:
                self._container_open = True

        if skill == "APPROACH" and self._shift_m and not self._shifted_once:
            self._shift_armed = True
        if not self._tabletop:
            for eff in action.effects:
                if eff not in {"holding_object", "object_at_goal"}:
                    self._active_effects[eff] = True

        observation = self.observe()
        return StepFeedback(
            accepted=True,
            # The workstation executor verifies completion from world-state evidence.
            done=not self._tabletop and bool(observation.active_effects.get("object_at_goal")),
            message=f"executed {skill}",
            physics_steps=physics_steps,
            sim_time_s=round(self._sim_time_s, 6),
            safety_violation=self._safety_violation,
            observation=observation,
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
        if name == "workspace_bounds":
            return {"x": [0.1, 0.8], "y": [-0.5, 0.5], "z": [0.0, 0.8]}
        if name == "reset_scene":
            request = SimulationReset.from_payload(params or {})
            seed = self._seed + 1 if request.seed is None else request.seed
            observation = self.start_episode(
                task_id=self._task_id, seed=seed, episode_id=self._episode_id
            )
            return {"observation": observation.model_dump(mode="json")}
        if name == "inject_fault":
            update = SimulationFaultUpdate.from_payload(params or {})
            fault, parameters = update.fault_type, update.parameters
            if fault == "TARGET_MOTION":
                self._motion_speed = float(parameters["speed_m_s"]) * float(
                    parameters["direction_y"]
                )
                self._motion_until_s = self._sim_time_s + float(parameters["duration_s"])
            elif fault == "OBJECT_SLIP":
                self._force_slip = True
            elif fault == "FRICTION_VARIATION":
                self._friction = float(parameters["friction_coefficient"])
            elif fault == "PAYLOAD_MASS_VARIATION":
                self._object_mass = float(parameters["object_mass_kg"])
            elif fault == "CAMERA_NOISE":
                self._depth_noise_m = float(parameters["depth_noise_m"])
                self._invalid_depth_fraction = float(parameters["invalid_depth_fraction"])
            elif fault == "CLEAR_CAMERA_NOISE":
                self._depth_noise_m = self._invalid_depth_fraction = 0.0
            else:
                raise ValueError("请指定可注入的物理或传感故障")
            return {"applied": True, "fault_type": fault}
        raise KeyError(f"unsupported query {name!r}")
