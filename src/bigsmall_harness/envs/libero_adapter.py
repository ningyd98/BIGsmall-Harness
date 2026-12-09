"""LIBERO / LIBERO-PRO / LIBERO-Long++ EnvAdapter with non-pausing SIM_TIME_V1 world clock.

Runs inside the isolated Python 3.11 `.envs/libero` worker via SubprocessBenchmarkHost so the
Python 3.12 harness orchestrator remains cleanly decoupled from robosuite/LIBERO dependencies.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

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

LiberoSuiteName = Literal[
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
]
PerturbationMode = Literal["none", "object_shift", "camera_noise", "world_clock_drift"]


def _encode_rgb_png_b64(array: Any) -> tuple[str, int, int, np.ndarray]:
    arr = np.asarray(array, dtype=np.uint8)
    # Robosuite renders upside-down OpenGL frames by default; flip vertically for human/VLM view.
    if arr.ndim == 3:
        arr = np.flipud(arr)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    thumb = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
    return base64.b64encode(buf.getvalue()).decode("ascii"), int(img.width), int(img.height), thumb


def _quat_xyzw_to_axisangle(quat: Any) -> tuple[float, float, float]:
    arr = np.asarray(quat, dtype=float).reshape(-1)
    if arr.size != 4:
        return (0.0, 0.0, 0.0)
    w = float(np.clip(arr[3], -1.0, 1.0))
    den = float(math.sqrt(max(1.0 - w * w, 0.0)))
    if den <= 1e-10:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.acos(w)
    return (
        float(arr[0]) / den * angle,
        float(arr[1]) / den * angle,
        float(arr[2]) / den * angle,
    )


class LiberoBenchmarkAdapter(EnvAdapter):
    """Benchmark-neutral LIBERO adapter supporting dual-track actions and non-pausing hold()."""

    def __init__(
        self,
        *,
        suite: LiberoSuiteName = "libero_spatial",
        camera_size: int = 128,
        control_freq: int = 20,
        max_steps: int = 2400,
        perturbation_mode: PerturbationMode = "none",
        max_tasks: int = 10,
        mujoco_gl: str | None = None,
    ) -> None:
        if mujoco_gl:
            os.environ["MUJOCO_GL"] = mujoco_gl
            os.environ["PYOPENGL_PLATFORM"] = mujoco_gl
        elif "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

        self._suite_name: LiberoSuiteName = suite
        self._camera_size = camera_size
        self._control_freq = control_freq
        self._max_steps = max_steps
        self._perturbation_mode: PerturbationMode = perturbation_mode
        self._max_tasks = max_tasks

        self._env: Any = None
        self._suite_obj: Any = None
        self._last_raw_obs: dict[str, Any] = {}
        self._episode_id = "uninitialized"
        self._task_id = f"{suite}:0"
        self._seed = 0
        self._step_index = 0
        self._control_steps = 0
        self._hold_control_steps = 0
        self._action_control_steps = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._gripper_cmd = -1.0  # -1 = open, +1 = close in robosuite OSC_POSE
        self._done_flag = False
        self._safety_violation = False
        self._prev_eef_pos: np.ndarray | None = None
        self._total_eef_path_m = 0.0
        self._min_eef_z_m = 2.0
        self._grasp_contact_steps = 0
        self._scene_context_epoch = 0
        self._epoch_ref_eef: np.ndarray | None = None
        self._epoch_ref_thumb: np.ndarray | None = None
        self._task_cache: tuple[BenchmarkTaskSpec, ...] | None = None

    def _load_suite(self) -> Any:
        if self._suite_obj is not None:
            return self._suite_obj
        from libero.libero import benchmark as libero_benchmark

        bench_dict = libero_benchmark.get_benchmark_dict()
        if self._suite_name not in bench_dict:
            raise ValueError(
                f"unknown LIBERO suite {self._suite_name!r}; available={sorted(bench_dict)}"
            )
        self._suite_obj = bench_dict[self._suite_name]()
        return self._suite_obj

    def _build_tasks(self) -> tuple[BenchmarkTaskSpec, ...]:
        if self._task_cache is not None:
            return self._task_cache
        try:
            suite_obj = self._load_suite()
            count = min(int(suite_obj.get_num_tasks()), self._max_tasks)
            specs: list[BenchmarkTaskSpec] = []
            for idx in range(count):
                task = suite_obj.get_task(idx)
                specs.append(
                    BenchmarkTaskSpec(
                        task_id=f"{self._suite_name}:{idx}",
                        seeds=(0, 1, 2),
                        instruction=str(task.language),
                        max_steps=self._max_steps,
                        native={
                            "suite": self._suite_name,
                            "task_index": idx,
                            "task_name": str(task.name),
                            "bddl_file": str(task.bddl_file),
                            "perturbation_mode": self._perturbation_mode,
                        },
                    )
                )
            self._task_cache = tuple(specs)
        except ImportError:
            self._task_cache = (
                BenchmarkTaskSpec(
                    task_id=f"{self._suite_name}:0",
                    seeds=(0, 1, 2),
                    instruction="LIBERO task 0 (install .envs/libero to enumerate full suite)",
                    max_steps=self._max_steps,
                    native={"suite": self._suite_name, "task_index": 0},
                ),
            )
        return self._task_cache

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="libero",
            benchmark_version=f"1.0.0-{self._suite_name}",
            adapter_version="1.2.0",
            transport="subprocess",
            runtime_profile="libero",
            clock_domain="SIM_TIME_V1",
            safety_profile="libero",
            resources=ResourceSpec(gpus=0, cpus=2.0, memory_mb=4096, startup_timeout_s=90.0),
            capabilities=CapabilitiesSpec(
                action_schema={
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string"},
                        "delta_pose": {"type": "array", "minItems": 3, "maxItems": 3},
                        "target_pose": {"type": "array", "minItems": 3, "maxItems": 3},
                        "chunk": {"type": "array"},
                    },
                },
                observation_channels=("agentview_rgb", "eye_in_hand_rgb", "proprio"),
            ),
            tasks=self._build_tasks(),
        )

    def _parse_task_index(self, task_id: str) -> int:
        if ":" in task_id:
            suite_part, idx_str = task_id.split(":", 1)
            if (
                suite_part
                in {
                    "libero_spatial",
                    "libero_object",
                    "libero_goal",
                    "libero_10",
                    "libero_90",
                }
                and suite_part != self._suite_name
            ):
                self._suite_name = suite_part  # type: ignore[assignment]
                self._suite_obj = None
                self._task_cache = None
            return int(idx_str)
        return int(task_id)

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.close()
        task_idx = self._parse_task_index(task_id)
        suite_obj = self._load_suite()
        task = suite_obj.get_task(task_idx)
        bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=self._camera_size,
            camera_widths=self._camera_size,
            control_freq=self._control_freq,
            horizon=max(self._max_steps * 2, 3000),
        )
        self._env.seed(seed)
        raw_obs = self._env.reset()

        init_states = suite_obj.get_task_init_states(task_idx)
        if len(init_states) > 0:
            chosen_state = init_states[seed % len(init_states)]
            raw_obs = self._env.set_init_state(chosen_state)

        # Apply optional LIBERO-PRO style deterministic initial perturbation (strictly offline).
        if self._perturbation_mode == "object_shift":
            rng = np.random.default_rng(seed + 10_000)
            sim = self._env.env.sim
            for joint_name in sim.model.joint_names:
                if "robot" not in joint_name and "gripper" not in joint_name:
                    try:
                        qpos_addr = sim.model.get_joint_qpos_addr(joint_name)
                        if isinstance(qpos_addr, tuple) and (qpos_addr[1] - qpos_addr[0]) == 7:
                            shift = rng.uniform(-0.025, 0.025, size=2)
                            sim.data.qpos[qpos_addr[0]] += float(shift[0])
                            sim.data.qpos[qpos_addr[0] + 1] += float(shift[1])
                            break
                    except Exception:  # noqa: BLE001
                        continue
            sim.forward()

        # Let scene settle for 10 neutral steps (standard LIBERO protocol).
        neutral = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=float)
        for _ in range(10):
            raw_obs, _, _, _ = self._env.step(neutral)

        self._last_raw_obs = dict(raw_obs)
        self._episode_id = episode_id
        self._task_id = task_id
        self._seed = seed
        self._step_index = 0
        self._control_steps = 0
        self._hold_control_steps = 0
        self._action_control_steps = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._gripper_cmd = -1.0
        self._done_flag = False
        self._safety_violation = False
        eef0 = np.asarray(raw_obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float)
        self._prev_eef_pos = eef0.copy()
        self._total_eef_path_m = 0.0
        self._min_eef_z_m = float(eef0[2])
        self._grasp_contact_steps = 0
        self._scene_context_epoch = 0
        self._epoch_ref_eef = None
        self._epoch_ref_thumb = None
        return self.observe()

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("LIBERO episode not started; call start_episode() first")
        return self._env

    def observe(self) -> ObservationPayload:
        self._require_env()
        raw = self._last_raw_obs
        cameras: list[CameraFramePayload] = []
        agentview_thumb: np.ndarray | None = None

        for key, cam_id in (
            ("agentview_image", "agentview_rgb"),
            ("robot0_eye_in_hand_image", "eye_in_hand_rgb"),
        ):
            if key in raw and raw[key] is not None:
                arr = np.asarray(raw[key], dtype=np.uint8)
                if self._perturbation_mode == "camera_noise":
                    rng = np.random.default_rng(self._seed * 1000 + self._step_index)
                    noise = rng.normal(0.0, 8.0, size=arr.shape)
                    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                b64, w, h, thumb = _encode_rgb_png_b64(arr)
                if cam_id == "agentview_rgb":
                    agentview_thumb = thumb
                cameras.append(
                    CameraFramePayload(
                        camera_id=cam_id,
                        width=w,
                        height=h,
                        rgb_png_base64=b64,
                        calibration_version=f"libero-{self._suite_name}-v1",
                    )
                )

        eef_pos = np.asarray(raw.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float)
        gripper_q = np.asarray(raw.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=float)
        gripper_width = float(abs(gripper_q[0] - gripper_q[-1])) if gripper_q.size >= 2 else 0.04
        gripper_open = gripper_width > 0.035
        gripper_holding_contact = (self._gripper_cmd > 0.0) and (0.011 < gripper_width < 0.072)
        eef_lifted = float(eef_pos[2]) >= 1.05

        # Hysteresis scene context epoch: immune to sub-mm static hold jitter or 1-LSB render
        # noise while reliably invalidating context_hash on >=4cm EEF motion or real scene shifts.
        if self._epoch_ref_eef is None:
            self._epoch_ref_eef = eef_pos.copy()
            self._epoch_ref_thumb = agentview_thumb
        else:
            eef_shift = float(np.linalg.norm(eef_pos - self._epoch_ref_eef))
            visual_shift = (
                float(np.mean(np.abs(agentview_thumb - self._epoch_ref_thumb)))
                if (agentview_thumb is not None and self._epoch_ref_thumb is not None)
                else 0.0
            )
            if eef_shift >= 0.04 or visual_shift >= 6.0:
                self._scene_context_epoch += 1
                self._epoch_ref_eef = eef_pos.copy()
                self._epoch_ref_thumb = agentview_thumb

        ctx_raw = (
            f"{self._episode_id}:{self._task_id}:libero-{self._suite_name}-v1:"
            f"{int(gripper_open)}:epoch{self._scene_context_epoch}"
        )
        ctx_hash = hashlib.sha256(ctx_raw.encode("utf-8")).hexdigest()[:16]

        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index:04d}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(self._sim_time_s, 6),
            wall_time_s=round(time.monotonic() - self._wall_t0, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=self._sim_time_s),
            context_hash=ctx_hash,
            calibration_version=f"libero-{self._suite_name}-v1",
            available_sensors=("agentview_rgb", "eye_in_hand_rgb", "proprio", "overhead_rgbd"),
            tcp_pose=(
                float(eef_pos[0]),
                float(eef_pos[1]),
                float(eef_pos[2]),
                *_quat_xyzw_to_axisangle(raw.get("robot0_eef_quat", [0.0, 0.0, 0.0, 1.0])),
            ),
            gripper_open=gripper_open,
            gripper_finger_positions_m=(
                float(gripper_q[0]) if gripper_q.size >= 1 else 0.04,
                float(gripper_q[1]) if gripper_q.size >= 2 else -0.04,
            ),
            estop_engaged=self._safety_violation,
            cameras=tuple(cameras),
            active_effects={
                "gripper_open": gripper_open,
                "gripper_closed": not gripper_open,
                "gripper_holding_contact": gripper_holding_contact,
                "eef_lifted": eef_lifted,
            },
            metadata={
                "suite": self._suite_name,
                "control_steps": self._control_steps,
                "gripper_width_m": round(gripper_width, 5),
                "perturbation_mode": self._perturbation_mode,
                "vla_proprio": {
                    "eef_pos_m": [float(v) for v in raw.get("robot0_eef_pos", [0.0, 0.0, 0.0])],
                    "eef_quat": [
                        float(v) for v in raw.get("robot0_eef_quat", [1.0, 0.0, 0.0, 0.0])
                    ],
                    "finger_positions_m": [
                        float(v) for v in raw.get("robot0_gripper_qpos", [0.04, -0.04])
                    ],
                },
            },
        )

    def _step_raw_vector(self, vec7: np.ndarray, *, repeats: int = 1, is_hold: bool = False) -> int:
        env = self._require_env()
        clipped = np.clip(vec7, -1.0, 1.0)
        executed = 0
        for _ in range(max(1, repeats)):
            if self._done_flag:
                break
            raw_obs, _, step_done, _ = env.step(clipped)
            self._last_raw_obs = dict(raw_obs)
            self._control_steps += 1
            if is_hold:
                self._hold_control_steps += 1
            else:
                self._action_control_steps += 1
            executed += 1
            self._sim_time_s += 1.0 / float(self._control_freq)

            eef_now = np.asarray(raw_obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float)
            if self._prev_eef_pos is not None:
                self._total_eef_path_m += float(np.linalg.norm(eef_now - self._prev_eef_pos))
            self._prev_eef_pos = eef_now.copy()
            self._min_eef_z_m = min(self._min_eef_z_m, float(eef_now[2]))
            gq = np.asarray(raw_obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=float)
            gw = float(abs(gq[0] - gq[-1])) if gq.size >= 2 else 0.04
            if (self._gripper_cmd > 0.0) and (0.011 < gw < 0.072):
                self._grasp_contact_steps += 1

            if step_done or bool(env.check_success()):
                self._done_flag = True
                break
        return executed

    def _execute_eef_pose(self, target_pose: Any, *, grip: float, max_substeps: int = 15) -> int:
        tx, ty, tz = float(target_pose[0]), float(target_pose[1]), float(target_pose[2])
        prev_grip = self._gripper_cmd
        self._gripper_cmd = grip
        total = 0
        for _ in range(max(1, min(max_substeps, 25))):
            if self._done_flag:
                break
            cur = np.asarray(self._last_raw_obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float)
            err = np.array([tx, ty, tz], dtype=float) - cur
            if float(np.linalg.norm(err)) <= 0.015:
                break
            cmd_xyz = np.clip(err * 8.0, -1.0, 1.0)
            vec = np.array([cmd_xyz[0], cmd_xyz[1], cmd_xyz[2], 0.0, 0.0, 0.0, grip], dtype=float)
            total += self._step_raw_vector(vec, repeats=1)

        # Always actuate the gripper when a state transition is requested, even if already at pose.
        if not self._done_flag and (abs(grip - prev_grip) > 0.1):
            grip_vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip], dtype=float)
            total += self._step_raw_vector(grip_vec, repeats=10)
        elif not self._done_flag and total == 0:
            hold_vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip], dtype=float)
            total += self._step_raw_vector(hold_vec, repeats=2)
        return total

    def _execute_skill(self, skill: str) -> tuple[bool, int]:
        upper = skill.upper()
        if upper in {"OPEN_GRIPPER", "RELEASE"}:
            self._gripper_cmd = -1.0
            vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=float)
            return True, self._step_raw_vector(vec, repeats=10)
        if upper in {"CLOSE_GRIPPER", "GRASP"}:
            self._gripper_cmd = 1.0
            vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
            return True, self._step_raw_vector(vec, repeats=10)
        if upper == "RETREAT":
            vec = np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=float)
            return True, self._step_raw_vector(vec, repeats=10)
        return False, 0

    def hold(self, duration_s: float) -> StepFeedback:
        self._require_env()
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative")
        steps = max(1, int(round(duration_s * self._control_freq))) if duration_s > 0 else 0
        executed = 0
        if steps > 0 and not self._done_flag:
            hold_vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=float)
            executed = self._step_raw_vector(hold_vec, repeats=steps, is_hold=True)
        self._step_index += 1
        obs = self.observe()
        return StepFeedback(
            accepted=True,
            done=self._done_flag or (self._control_steps >= self._max_steps),
            message=f"held LIBERO physics for {duration_s:.3f}s ({executed} control steps)",
            physics_steps=executed,
            sim_time_s=obs.sim_time_s,
            safety_violation=self._safety_violation,
            observation=obs,
        )

    def step(self, action: ActionPayload) -> StepFeedback:
        self._require_env()
        self._step_index += 1
        if action.kind == "hold":
            return self.hold(action.hold_duration_s or 0.25)
        if action.kind == "observe":
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=self._done_flag or (self._control_steps >= self._max_steps),
                message="observed",
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        if action.kind == "stop":
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=True,
                message="stopped by agent",
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        total_steps = 0
        if action.kind == "action_chunk" and action.chunk:
            for item in action.chunk[:4]:
                if self._done_flag:
                    break
                if item.get("skill_name"):
                    ok, n_steps = self._execute_skill(str(item["skill_name"]))
                    if ok:
                        total_steps += n_steps
                    continue
                if item.get("target_pose") is not None:
                    grip = float(item.get("gripper", self._gripper_cmd))
                    total_steps += self._execute_eef_pose(
                        item["target_pose"],
                        grip=grip,
                        max_substeps=int(item.get("max_substeps", 12)),
                    )
                    continue
                if item.get("raw_action") is not None:
                    vec = np.asarray(item["raw_action"], dtype=float).reshape(-1)
                    if vec.size < 7:
                        vec = np.pad(vec, (0, 7 - vec.size))
                    self._gripper_cmd = float(vec[6])
                    repeats = max(1, min(int(item.get("repeats", 1)), 15))
                    total_steps += self._step_raw_vector(vec[:7], repeats=repeats)
                    continue
                raw_delta = item.get("delta_pose") or [0.0, 0.0, 0.0]
                grip = float(item.get("gripper", self._gripper_cmd))
                self._gripper_cmd = grip
                repeats = max(1, min(int(item.get("repeats", 5)), 15))
                vec = np.array(
                    [
                        float(raw_delta[0]) * 10.0,
                        float(raw_delta[1]) * 10.0,
                        float(raw_delta[2]) * 10.0,
                        0.0,
                        0.0,
                        0.0,
                        grip,
                    ],
                    dtype=float,
                )
                total_steps += self._step_raw_vector(vec, repeats=repeats)
        elif action.kind == "directional_delta" and action.delta_pose is not None:
            dx, dy, dz = action.delta_pose
            grip = float(action.params.get("gripper", self._gripper_cmd))
            self._gripper_cmd = grip
            repeats = max(1, min(int(action.params.get("repeats", 6)), 15))
            vec = np.array([dx * 10.0, dy * 10.0, dz * 10.0, 0.0, 0.0, 0.0, grip], dtype=float)
            total_steps += self._step_raw_vector(vec, repeats=repeats)
        elif action.kind == "eef_pose" and action.target_pose is not None:
            grip = float(action.params.get("gripper", self._gripper_cmd))
            max_substeps = int(action.params.get("max_substeps", 15))
            total_steps += self._execute_eef_pose(
                action.target_pose, grip=grip, max_substeps=max_substeps
            )
        elif action.kind == "skill":
            skill = (action.skill_name or "").upper()
            ok, n_steps = self._execute_skill(skill)
            if not ok:
                obs = self.observe()
                return StepFeedback(
                    accepted=False,
                    done=self._done_flag or (self._control_steps >= self._max_steps),
                    error_code="UNSUPPORTED_SKILL",
                    message=f"unsupported LIBERO skill: {skill}",
                    physics_steps=0,
                    sim_time_s=obs.sim_time_s,
                    observation=obs,
                )
            total_steps += n_steps
        else:
            obs = self.observe()
            return StepFeedback(
                accepted=False,
                done=self._done_flag or (self._control_steps >= self._max_steps),
                error_code="INVALID_ACTION_PAYLOAD",
                message=f"action kind {action.kind!r} missing required target/delta/chunk",
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        obs = self.observe()
        return StepFeedback(
            accepted=True,
            done=self._done_flag or (self._control_steps >= self._max_steps),
            message=f"libero executed {action.kind} ({total_steps} control steps)",
            physics_steps=total_steps,
            sim_time_s=obs.sim_time_s,
            safety_violation=self._safety_violation,
            observation=obs,
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        env = self._require_env()
        success = bool(env.check_success())
        return OfflineEvaluation(
            physical_success=success,
            score=1.0 if success else 0.0,
            safety_violation=self._safety_violation,
            failure_reason=None if success else "LIBERO_BDDL_GOAL_NOT_SATISFIED",
            native_metrics={
                "suite": self._suite_name,
                "task_id": self._task_id,
                "control_steps": self._control_steps,
                "action_control_steps": self._action_control_steps,
                "hold_control_steps": self._hold_control_steps,
                "sim_time_s": round(self._sim_time_s, 5),
                "total_eef_path_m": round(self._total_eef_path_m, 4),
                "min_eef_z_m": round(self._min_eef_z_m, 4),
                "grasp_contact_steps": self._grasp_contact_steps,
                "perturbation_mode": self._perturbation_mode,
            },
        )

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        del params
        if name == "workspace_bounds":
            return {"x": [-0.65, 0.65], "y": [-0.65, 0.65], "z": [0.65, 1.45]}
        if name == "suite_info":
            return {
                "suite": self._suite_name,
                "control_freq_hz": self._control_freq,
                "camera_size": self._camera_size,
                "perturbation_mode": self._perturbation_mode,
            }
        raise KeyError(f"unsupported query {name!r}")

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
                import gc

                gc.collect()
