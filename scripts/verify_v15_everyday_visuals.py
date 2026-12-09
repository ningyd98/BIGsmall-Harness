#!/usr/bin/env python3
"""Run the v1.5 visual and physics acceptance checks using only local Ollama."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import rerun as rr
from PIL import Image

from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import BEAD_COUNT
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.evaluation.runner import AgentPresetConfig, _build_pipeline, _build_planner
from bigsmall_harness.protocols import InProcessBenchmarkClient
from bigsmall_harness.runtime import AgentRunConfig, EmbodiedAgent
from bigsmall_harness.schemas import (
    ActionPayload,
    EpisodeResultV1,
    ObservationPayload,
    StepFeedback,
)
from bigsmall_harness.schemas.models import ProvenanceRecord
from bigsmall_harness.schemas.scene_spec import EVERYDAY_DUAL_SCENE_IDS, EVERYDAY_SCENE_IDS

DEFAULT_OUTPUT = Path(__file__).parent.parent / "results/v15/visual_checks"
POUR_SCENES = {"S-F2", "S-F2b"}
MIN_SPATIAL_VARIANCE = 25.0
STATIC_PROBE_S = 0.5
MIN_CAPSULE_CLEARANCE_M = 0.020
MAX_STATIC_DRIFT_N = 0.5
MAX_BEAD_DISTANCE_M = 2.0

PRESET = AgentPresetConfig(
    agent_id="M7_zs_full_local",
    planner_kind="generalized_scene",
    method="M7_zs_full_local",
    use_cloud=False,
    max_cloud_calls=0,
    edge_backend="ollama",
    edge_model="qwen3-vl-candidate:4b-instruct",
    edge_base_url="http://127.0.0.1:11434/v1",
    dynamic_servo=True,
    max_turns=18,
)


@dataclass(frozen=True)
class Sample:
    observation: ObservationPayload
    telemetry: dict[str, Any]


class VisualAuditAdapter(GeneralizedMujocoAdapter):
    """Evaluator-side recorder. Simulator diagnostics never enter the returned observations."""

    def __init__(self) -> None:
        super().__init__()
        self.seed: int | None = None
        self.samples: list[Sample] = []
        self.actions: list[dict[str, Any]] = []
        self.static_drift_n: float | None = None
        self.initial_capsule_clearance_m: float | None = None
        self.minimum_capsule_clearance_m: float | None = None
        self.arm_collisions = 0
        self.initial_free_beads = 0
        self.initial_beads_in_kettle = 0
        self.bead_coordinates_finite = True
        self.max_bead_distance_m = 0.0
        self._bead_ids = np.empty(0, dtype=np.intp)

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        observation = super().start_episode(task_id=task_id, seed=seed, episode_id=episode_id)
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("场景没有创建 MuJoCo 运行时")
        if runtime.dual:
            self.initial_capsule_clearance_m = runtime.min_arm_capsule_distance()
        if task_id in POUR_SCENES:
            self._inspect_initial_beads(runtime)
            environment_hook = runtime._environment_step_hook

            def monitor_beads() -> None:
                if environment_hook is not None:
                    environment_hook()
                self._observe_bead_extent(runtime)

            runtime.set_environment_step_hook(monitor_beads)
        # A separate copy of the reset state measures drift without moving the episode clock.
        with closing(SceneRuntime(runtime.built, width=160, height=120)) as idle:
            idle.hold(STATIC_PROBE_S)
            self.static_drift_n = float(idle.telemetry()["peak_wrist_force_n"])
        return observation

    def observe(self) -> ObservationPayload:
        observation = super().observe()
        runtime = self._runtime
        if runtime is not None:
            self._observe_bead_extent(runtime)
            self.arm_collisions = len(runtime.arm_collision_events)
            if runtime.dual:
                self.minimum_capsule_clearance_m = runtime.min_clearance_m
            self.samples.append(Sample(observation, runtime.telemetry()))
        return observation

    def step(self, action: ActionPayload) -> StepFeedback:
        feedback = super().step(action)
        self.actions.append(
            {
                "skill": action.skill_name,
                "kind": action.kind,
                "accepted": feedback.accepted,
                "error_code": feedback.error_code,
                "sim_time_s": feedback.sim_time_s,
                "physics_steps": feedback.physics_steps,
            }
        )
        return feedback

    def _inspect_initial_beads(self, runtime: SceneRuntime) -> None:
        model = runtime.model
        self._bead_ids = np.asarray(
            [body for body in range(model.nbody) if model.body(body).name.startswith("bead_")],
            dtype=np.intp,
        )
        joints = model.body_jntadr[self._bead_ids]
        free = (
            (joints >= 0)
            & (model.body_jntnum[self._bead_ids] == 1)
            & (model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_FREE)
        )
        self.initial_free_beads = int(np.count_nonzero(free))
        kettle = runtime.data.body("kettle")
        points = runtime.data.xpos[self._bead_ids]
        relative = (points - kettle.xpos) @ kettle.xmat.reshape(3, 3)
        # Interior faces of the native kettle collision geoms, in its body frame.
        interior_min = np.asarray(
            [
                _box_face(model, "kettle_rear_wall", 0, upper=True),
                _box_face(model, "kettle_wall_left", 1, upper=True),
                _box_face(model, "kettle_geom", 2, upper=True),
            ]
        )
        interior_max = np.asarray(
            [
                _box_face(model, "kettle_front_wall", 0, upper=False),
                _box_face(model, "kettle_wall_right", 1, upper=False),
                _box_face(model, "kettle_cover", 2, upper=False),
            ]
        )
        inside = ((relative > interior_min) & (relative < interior_max)).all(axis=1)
        self.initial_beads_in_kettle = int(np.count_nonzero(inside))
        self._observe_bead_extent(runtime)

    def _observe_bead_extent(self, runtime: SceneRuntime) -> None:
        if not self._bead_ids.size:
            return
        points = runtime.data.xpos[self._bead_ids]
        if not bool(np.isfinite(points).all()):
            self.bead_coordinates_finite = False
            return
        distance = float(np.linalg.norm(points, axis=1).max())
        self.max_bead_distance_m = max(self.max_bead_distance_m, distance)


def _box_face(model: mujoco.MjModel, name: str, axis: int, *, upper: bool) -> float:
    geom = model.geom(name)
    return float(geom.pos[axis] + (1.0 if upper else -1.0) * geom.size[axis])


def _save_keyframes(output: Path, scene_id: str, samples: list[Sample]) -> dict[str, float]:
    if not samples:
        return {}
    first, last = samples[0], samples[-1]
    t0, t1 = first.observation.sim_time_s, last.observation.sim_time_s
    middle = [sample for sample in samples if t0 < sample.observation.sim_time_s < t1]
    keyframes = {"init": first}
    if middle:
        half_time = (t0 + t1) / 2.0
        keyframes["mid"] = min(middle, key=lambda x: abs(x.observation.sim_time_s - half_time))
    if len(samples) > 1:
        keyframes["final"] = last
    variances: dict[str, float] = {}
    for phase, sample in keyframes.items():
        camera = next(
            camera for camera in sample.observation.cameras if camera.camera_id == "overhead_rgbd"
        )
        if camera.rgb_png_base64 is None:
            continue
        png = base64.b64decode(camera.rgb_png_base64, validate=True)
        with Image.open(io.BytesIO(png)) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=float)
        variances[phase] = float(pixels.var(axis=(0, 1)).max())
        (output / f"{scene_id}_{phase}.png").write_bytes(png)
    return variances


def _save_recording(
    path: Path, samples: list[Sample], actions: list[dict[str, Any]], report: dict[str, Any]
) -> None:
    with rr.RecordingStream("bigsmall-harness-v15") as recording:
        recording.save(path)
        recording.log(
            "episode/checks",
            rr.TextDocument(json.dumps(report, ensure_ascii=False, indent=2)),
            static=True,
        )
        for sequence, sample in enumerate(samples):
            observation = sample.observation
            recording.set_time("simulation", duration=observation.sim_time_s)
            recording.set_time("frame", sequence=sequence)
            for camera in observation.cameras:
                if camera.rgb_png_base64 is not None:
                    png = base64.b64decode(camera.rgb_png_base64, validate=True)
                    recording.log(
                        f"cameras/{camera.camera_id}",
                        rr.EncodedImage(contents=png, media_type="image/png"),
                    )
            for sensor_name, wrench in (
                ("primary", observation.wrist_wrench_nm),
                ("secondary", observation.secondary_wrist_wrench_nm),
            ):
                if wrench is not None:
                    for axis, value in zip(
                        ("Fx_N", "Fy_N", "Fz_N", "Tx_Nm", "Ty_Nm", "Tz_Nm"),
                        wrench,
                        strict=True,
                    ):
                        recording.log(f"wrist/{sensor_name}/{axis}", rr.Scalars([value]))
            for name, value in sample.telemetry.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    recording.log(f"runtime/{name}", rr.Scalars([value]))
        recording.disable_timeline("frame")
        for action in actions:
            recording.set_time("simulation", duration=float(action["sim_time_s"]))
            recording.log("episode/actions", rr.TextLog(json.dumps(action, ensure_ascii=False)))
        recording.flush(timeout_sec=20.0)


def _run_scene(
    scene_id: str, output: Path, run_id: str
) -> tuple[VisualAuditAdapter, EpisodeResultV1 | None, str | None]:
    adapter = VisualAuditAdapter()
    try:
        adapter.configure_for_agent(
            camera_policy=PRESET.camera_policy,
            moka_overlay=PRESET.moka_overlay,
            dynamic_servo=PRESET.dynamic_servo,
            safety_shield=PRESET.enable_safety_shield,
        )
        with closing(InProcessBenchmarkClient(adapter)) as client:
            manifest = client.manifest()
            task = next((task for task in manifest.tasks if task.task_id == scene_id), None)
            if task is None:
                raise RuntimeError(f"适配器尚未注册场景 {scene_id}")
            seed = task.seeds[0]
            adapter.seed = seed
            provenance = ProvenanceRecord(
                benchmark=manifest.benchmark,
                manifest_sha256=manifest.canonical_sha256(),
                agent_id=PRESET.agent_id,
                agent_config_sha256=PRESET.config_sha256(),
                clock_domain=PRESET.clock_domain,
                transport="inprocess",
                safety_profile=PRESET.safety_profile,
            )
            agent = EmbodiedAgent(
                planner=_build_planner(PRESET),
                pipeline=_build_pipeline(PRESET, seed=seed),
                config=AgentRunConfig(agent_id=PRESET.agent_id, max_turns=PRESET.max_turns),
            )
            result = agent.run_episode(
                client=client,
                run_id=run_id,
                case_id=scene_id,
                task_id=scene_id,
                seed=seed,
                instruction=task.instructions_by_seed.get(str(seed), task.instruction),
                provenance=provenance,
                trace_dir=output / "traces" / scene_id,
            )
    except Exception as exc:
        return adapter, None, f"{type(exc).__name__}: {exc}"
    finally:
        adapter.close()
    return adapter, result, None


def _check_scene(scene_id: str, output: Path, run_id: str) -> dict[str, Any]:
    adapter, result, error = _run_scene(scene_id, output, run_id)
    variances = _save_keyframes(output, scene_id, adapter.samples)
    checks = {
        "three_nonuniform_keyframes": (
            len(variances) == 3
            and all(value > MIN_SPATIAL_VARIANCE for value in variances.values())
        ),
        "wrist_static_drift_below_0_5_n": (
            adapter.static_drift_n is not None and adapter.static_drift_n < MAX_STATIC_DRIFT_N
        ),
        "local_vision_planner": (
            result is not None
            and result.planner_source == "edge_vlm"
            and result.images_sent_count > 0
            and result.edge_requests > 0
            and result.cloud_requests == 0
            and result.estimated_cost_usd == 0.0
        ),
        "multiple_physical_skills": len(
            {
                action["skill"]
                for action in adapter.actions
                if action["kind"] == "skill" and action["accepted"] and action["physics_steps"] > 0
            }
        )
        >= 2,
        "offline_success": result is not None and result.physical_success,
        "no_hard_safety_violation": (
            result is not None and not result.safety_violation and adapter.arm_collisions == 0
        ),
    }
    if scene_id in EVERYDAY_DUAL_SCENE_IDS:
        checks["dual_capsule_clearance"] = (
            adapter.initial_capsule_clearance_m is not None
            and adapter.initial_capsule_clearance_m >= MIN_CAPSULE_CLEARANCE_M
            and adapter.minimum_capsule_clearance_m is not None
            and adapter.minimum_capsule_clearance_m >= MIN_CAPSULE_CLEARANCE_M
        )
    if scene_id in POUR_SCENES:
        checks["forty_free_beads_initially_in_kettle"] = (
            adapter.initial_free_beads == adapter.initial_beads_in_kettle == BEAD_COUNT
            and len(adapter._bead_ids) == BEAD_COUNT
        )
        checks["beads_finite_and_inside_2_m"] = (
            adapter.bead_coordinates_finite and adapter.max_bead_distance_m < MAX_BEAD_DISTANCE_M
        )
    report: dict[str, Any] = {
        "scene_id": scene_id,
        "seed": adapter.seed,
        "checks": checks,
        "error": error,
        "keyframe_spatial_variance": variances,
        "static_wrist_force_drift_n": adapter.static_drift_n,
        "initial_capsule_clearance_m": adapter.initial_capsule_clearance_m,
        "minimum_capsule_clearance_m": adapter.minimum_capsule_clearance_m,
        "arm_collisions": adapter.arm_collisions,
        "initial_free_beads": adapter.initial_free_beads if scene_id in POUR_SCENES else None,
        "initial_beads_in_kettle": (
            adapter.initial_beads_in_kettle if scene_id in POUR_SCENES else None
        ),
        "max_bead_distance_m": adapter.max_bead_distance_m if scene_id in POUR_SCENES else None,
        "episode": json.loads(result.model_dump_json()) if result is not None else None,
    }
    if adapter.samples:
        path = output / f"{scene_id}.rrd"
        _save_recording(path, adapter.samples, adapter.actions, report)
        checks["rerun_recording"] = path.is_file() and path.stat().st_size > 0
    else:
        checks["rerun_recording"] = False
    report["ok"] = error is None and all(checks.values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", choices=EVERYDAY_SCENE_IDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.environ["BIGSMALL_VLM_ALLOW_PAID_CALL"] = "false"
    os.environ["REAL_MOTION_DISPATCH_ENABLED"] = "false"
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, (os.environ.get(name), "127.0.0.1")))
    scenes = tuple(dict.fromkeys(args.scene or EVERYDAY_SCENE_IDS))
    output: Path = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("v15-visual-%Y%m%dT%H%M%SZ")
    records: list[dict[str, Any]] = []
    summary = output / "summary.json"
    for scene_id in scenes:
        try:
            record = _check_scene(scene_id, output, run_id)
        except Exception as exc:
            record = {"scene_id": scene_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        records.append(record)
        state = "PASS" if record["ok"] else "FAIL"
        print(f"{scene_id} {state}", flush=True)
        summary.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "expected_scenes": len(scenes),
                    "recorded_scenes": len(records),
                    "passed_scenes": sum(case["ok"] for case in records),
                    "cases": records,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(summary)
    return 0 if all(case["ok"] for case in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
