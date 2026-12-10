"""Core 9 与日常接触场景的本地 MuJoCo 控制台。"""

from __future__ import annotations

import asyncio
import base64
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from bigsmall_harness.core.safety import SafetyLimits, SimToRealStage
from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.schemas.models import WristWrench
from bigsmall_harness.schemas.scene_spec import (
    ALL_SCENE_IDS,
    DUAL_ARM_SCENE_IDS,
    EVERYDAY_DUAL_SCENE_IDS,
    EVERYDAY_SCENE_IDS,
)
from bigsmall_harness.skills.everyday_steps import everyday_route
from bigsmall_harness.studio.session_io import GeneralizedStudioSample, export_generalized_rerun

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

_EVERYDAY_LABELS = {
    "S-F1": "笔记本翻盖",
    "S-F2": "水壶倒水",
    "S-F3": "插插座",
    "S-F1b": "双臂翻盖",
    "S-F2b": "双臂倒水",
    "S-F3b": "双臂插电",
}
_EVERYDAY_DEFAULT_SEEDS = {
    "S-F1": 2026128800,
    "S-F2": 2026128820,
    "S-F3": 2026128840,
    "S-F1b": 2026128860,
    "S-F2b": 2026128880,
    "S-F3b": 2026128900,
}
_EVERYDAY_FAULTS = {
    "S-F1": (("HINGE_STALL", "铰链阻滞/底座打滑"), ("BASE_SLIP", "铰链阻滞/底座打滑")),
    "S-F2": (("CUP_SHIFT", "倒水中途移杯"),),
    "S-F3": (("SOCKET_JAM", "插孔微偏卡阻"),),
}
_MEASURED_METRICS = (
    "lid_angle_deg",
    "beads_in_target_ratio",
    "spill_ratio",
    "plug_insertion_depth_m",
    "base_slip_m",
    "cup_displacement_m",
    "min_clearance_m",
    "peak_wrist_force_n",
    "peak_wrist_torque_nm",
)
_FT_BLOCK_REASONS = {"FORCE_LIMIT_EXCEEDED", "TORQUE_LIMIT_EXCEEDED"}
_LIMITS = SafetyLimits()
# MuJoCo binds its EGL context to the thread that resets and renders the scene.
_SCENE_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-mujoco")


async def _on_scene_worker[T](operation: Callable[[], T]) -> T:
    return await asyncio.get_running_loop().run_in_executor(_SCENE_WORKER, operation)


class V13ResetRequest(BaseModel):
    scene_id: str = "S-A1"
    seed: int | None = Field(default=None, ge=0)
    ood_mode: str = "none"
    language_variant: int = Field(default=0, ge=0, le=4)


class V13StepRequest(BaseModel):
    skill: str = "SCAN"
    params: dict[str, Any] = Field(default_factory=dict)
    arm: str | None = None


class V13ReinstructRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=4096)


class V13FaultRequest(BaseModel):
    fault_type: str
    parameters: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class V13WristTelemetry:
    episode_id: str | None = None
    sim_time_s: float | None = None
    running_skill: str | None = None
    wrist_wrench_nm: WristWrench | None = None
    secondary_wrist_wrench_nm: WristWrench | None = None


class V13Console:
    def __init__(self, stage: SimToRealStage = "simulation") -> None:
        self._stage = stage
        self._lock = threading.Lock()
        self._adapter: GeneralizedMujocoAdapter | None = None
        self._observation: ObservationPayload | None = None
        self._latest_wrist = V13WristTelemetry()
        self._last_result: dict[str, Any] | None = None
        self._evaluation: OfflineEvaluation | None = None
        self._physical_metrics: dict[str, float] = {}
        self._ft_blocks = 0
        self._ft_reason: str | None = None
        self._recording: list[GeneralizedStudioSample] = []

    def _require_adapter(self) -> GeneralizedMujocoAdapter:
        if self._adapter is None:
            raise HTTPException(status_code=409, detail="请先选择并重置场景")
        return self._adapter

    def _fault_choices(self, scene_id: str) -> list[dict[str, str]]:
        if self._stage != "simulation":
            return []
        return [
            {"fault_type": fault_type, "label": label}
            for fault_type, label in _EVERYDAY_FAULTS.get(scene_id.removesuffix("b"), ())
        ]

    def catalog(self) -> dict[str, Any]:
        scenes = []
        for scene_id in ALL_SCENE_IDS:
            dual = scene_id in DUAL_ARM_SCENE_IDS or scene_id in EVERYDAY_DUAL_SCENE_IDS
            entry: dict[str, Any] = {
                "scene_id": scene_id,
                "family": "dual_arm" if dual else "single_arm",
                "cameras": (
                    ["overhead_rgbd", "left_wrist_rgb", "right_wrist_rgb"]
                    if dual
                    else ["overhead_rgbd", "wrist_rgb"]
                ),
            }
            if scene_id in EVERYDAY_SCENE_IDS:
                entry.update(
                    label=_EVERYDAY_LABELS[scene_id],
                    everyday=True,
                    default_seed=_EVERYDAY_DEFAULT_SEEDS[scene_id],
                    faults=self._fault_choices(scene_id),
                )
            scenes.append(entry)
        return {
            "suite_id": "core9-v1",
            "stage": self._stage,
            "scenes": scenes,
            "ood_dimensions": ["OOD-1", "OOD-2", "OOD-3", "OOD-4"],
            "safety": {
                "real_motion_dispatch_enabled": False,
                "hardware_execution_gate": "LOCKED",
            },
        }

    def reset(self, request: V13ResetRequest) -> dict[str, Any]:
        if request.scene_id not in ALL_SCENE_IDS:
            raise HTTPException(status_code=422, detail="未知的泛化场景")
        from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

        with self._lock:
            self._close_episode()
            seed = request.seed
            if seed is None:
                seed = _EVERYDAY_DEFAULT_SEEDS.get(request.scene_id, 2026128100)
            adapter = GeneralizedMujocoAdapter(
                ood_mode=request.ood_mode,
                ood_language_variant=request.language_variant,
            )
            try:
                observation = adapter.start_episode(
                    task_id=request.scene_id,
                    seed=seed,
                    episode_id=f"studio-v13-{request.scene_id}-{seed}",
                )
                adapter.set_wrist_telemetry_observer(self._publish_wrist_sample)
            except Exception:
                adapter.close()
                raise
            self._adapter = adapter
            self._accept_observation(observation)
            self._capture("reset", {**request.model_dump(), "seed": seed})
            return self._snapshot()

    def _ft_shield(self) -> dict[str, Any]:
        return {
            "alert": self._ft_blocks > 0,
            "force_limit_n": _LIMITS.max_wrist_force_n,
            "torque_limit_nm": _LIMITS.max_wrist_torque_nm,
            "blocks": self._ft_blocks,
            "reason": self._ft_reason,
        }

    def _capture(self, event: str, detail: dict[str, Any]) -> None:
        observation = self._observation
        if observation is None:
            return
        # Offline judgements are dashboard data. The adapter keeps its online observation intact.
        if observation.metadata.get("scene_id") in EVERYDAY_SCENE_IDS:
            self._evaluation = self._require_adapter().evaluate_offline()
            native = self._evaluation.native_metrics
            self._physical_metrics = {
                name: value
                for name in _MEASURED_METRICS
                if isinstance(value := native.get(name), (int, float)) and math.isfinite(value)
            }
            blocks = int(native.get("ft_shield_blocks", 0))
            if blocks > self._ft_blocks:
                reason = (self._last_result or {}).get("error_code")
                self._ft_reason = reason if reason in _FT_BLOCK_REASONS else None
            self._ft_blocks = blocks
        self._recording.append(
            GeneralizedStudioSample(
                observation=observation,
                event=event,
                detail=detail,
                metrics=self._physical_metrics,
                ft_shield=self._ft_shield(),
            )
        )

    def _snapshot(self) -> dict[str, Any]:
        observation = self._observation
        scene_id = str(observation.metadata.get("scene_id") or "") if observation else ""
        state: dict[str, Any] = {
            "stage": self._stage,
            "faults": self._fault_choices(scene_id),
            "physical_metrics": self._physical_metrics,
            "ft_shield": self._ft_shield(),
        }
        if observation is None:
            return {**state, "observation": None}
        variant = observation.metadata.get("scene_variant")
        route = everyday_route(scene_id, str(variant or ""))
        native = self._evaluation.native_metrics if self._evaluation is not None else {}
        visual = observation.metadata.get("everyday_visual", {})
        free_socket_id = visual.get("free_socket_id") or visual.get("socket_reference", {}).get(
            "free_socket_id"
        )
        primary = observation.wrist_wrench_nm
        secondary = observation.secondary_wrist_wrench_nm
        return {
            **state,
            "observation_id": observation.observation_id,
            "episode_id": observation.episode_id,
            "sim_time_s": observation.sim_time_s,
            "scene_id": scene_id,
            "scene_variant": variant,
            "instruction": observation.metadata.get("instruction"),
            "next_skill": next(
                (
                    skill
                    for skill in route
                    if not observation.active_effects.get(f"{skill.lower()}_completed")
                ),
                None,
            ),
            "free_socket_id": free_socket_id,
            "queued_faults": native.get("queued_studio_faults", ()),
            "applied_disturbances": native.get("disturbances_applied", ()),
            "wrist_wrench_nm": primary,
            "wrist_force_n": math.hypot(*primary[:3]) if primary is not None else None,
            "wrist_torque_nm": math.hypot(*primary[3:]) if primary is not None else None,
            "secondary_wrist_wrench_nm": secondary,
            "secondary_wrist_force_n": math.hypot(*secondary[:3])
            if secondary is not None
            else None,
            "secondary_wrist_torque_nm": math.hypot(*secondary[3:])
            if secondary is not None
            else None,
            "cameras": [
                {
                    "camera_id": camera.camera_id,
                    "width": camera.width,
                    "height": camera.height,
                    "url": f"/api/v13/camera/{camera.camera_id}.png?t={observation.observation_id}",
                }
                for camera in observation.cameras
            ],
            "entities": list(observation.metadata.get("online_entities", {}).values()),
            "moka_global_ids": observation.metadata.get("moka_global_ids", []),
            "moka_overlay": observation.metadata.get("moka_overlay", []),
            "mtl": {
                "soft_violation": observation.metadata.get("online_mtl_soft_violation", False),
                "open_duration_s": observation.metadata.get("online_open_duration_s", 0.0),
            },
            "arm_states": observation.metadata.get("arms", {}),
            "active_effects": observation.active_effects,
            "safety": {"hardware_execution_gate": "LOCKED", "real_motion": False},
            "last_result": self._last_result,
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def wrist_telemetry(self) -> V13WristTelemetry:
        # The scene worker replaces the whole frozen sample. Polling reads it during motion.
        return self._latest_wrist

    def _publish_wrist_sample(
        self,
        sim_time_s: float,
        primary: WristWrench,
        secondary: WristWrench | None,
    ) -> None:
        self._latest_wrist = replace(
            self._latest_wrist,
            sim_time_s=sim_time_s if math.isfinite(sim_time_s) else None,
            wrist_wrench_nm=primary if all(math.isfinite(axis) for axis in primary) else None,
            secondary_wrist_wrench_nm=(
                secondary
                if secondary is not None and all(math.isfinite(axis) for axis in secondary)
                else None
            ),
        )

    def _accept_observation(self, observation: ObservationPayload) -> None:
        self._observation = observation
        self._latest_wrist = V13WristTelemetry(
            episode_id=observation.episode_id,
            sim_time_s=observation.sim_time_s,
            running_skill=self._latest_wrist.running_skill,
            wrist_wrench_nm=observation.wrist_wrench_nm,
            secondary_wrist_wrench_nm=observation.secondary_wrist_wrench_nm,
        )

    def _execute(self, action: ActionPayload) -> StepFeedback:
        adapter = self._require_adapter()
        self._latest_wrist = replace(self._latest_wrist, running_skill=action.skill_name)
        try:
            feedback = adapter.step(action)
            if feedback.observation is not None:
                self._accept_observation(feedback.observation)
            return feedback
        finally:
            self._latest_wrist = replace(self._latest_wrist, running_skill=None)

    def step(self, request: V13StepRequest) -> dict[str, Any]:
        with self._lock:
            action = ActionPayload(
                action_id=f"studio-{request.skill.lower()}",
                kind="skill",
                skill_name=request.skill,
                arm=request.arm,
                params=request.params,
            )
            feedback = self._execute(action)
            self._last_result = {
                "accepted": feedback.accepted,
                "done": feedback.done,
                "message": feedback.message,
                "error_code": feedback.error_code,
                "details": feedback.details,
            }
            self._capture("step", {**request.model_dump(), "feedback": self._last_result})
            return self._snapshot()

    def reinstruct(self, request: V13ReinstructRequest) -> dict[str, Any]:
        with self._lock:
            feedback = self._execute(
                ActionPayload(
                    action_id="studio-reinstruct",
                    kind="skill",
                    skill_name="REINSTRUCT",
                    params={"instruction": request.instruction},
                )
            )
            self._last_result = {
                "accepted": feedback.accepted,
                "message": feedback.message,
            }
            self._capture("reinstruct", {**request.model_dump(), "feedback": self._last_result})
            return self._snapshot()

    def fault(self, request: V13FaultRequest) -> dict[str, Any]:
        if self._stage != "simulation":
            raise HTTPException(status_code=403, detail="故障注入仅允许在 simulation 阶段使用")
        with self._lock:
            adapter = self._require_adapter()
            if request.fault_type.upper() == "CUP_SHIFT":
                if self._observation is not None and self._observation.active_effects.get(
                    "pour_liquid_completed"
                ):
                    raise HTTPException(status_code=409, detail="倒水已完成，无法预约移杯故障")
                request = request.model_copy(
                    update={
                        "parameters": {**request.parameters, "during_pour": True},
                    }
                )
            try:
                result = adapter.query("inject_fault", request.model_dump())
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            self._accept_observation(adapter.observe())
            self._capture("fault", {**request.model_dump(), "result": result})
            return {"result": result, "state": self._snapshot()}

    def evaluate(self) -> dict[str, Any]:
        with self._lock:
            adapter = self._require_adapter()
            evaluation = self._evaluation or adapter.evaluate_offline()
            return {
                "physical_success": evaluation.physical_success,
                "score": evaluation.score,
                "safety_violation": evaluation.safety_violation,
                "failure_reason": evaluation.failure_reason,
                "native_metrics": evaluation.native_metrics,
            }

    def export_rerun(self) -> Response:
        with self._lock:
            self._require_adapter()
            samples = tuple(self._recording)
        episode_id = samples[0].observation.episode_id
        try:
            with TemporaryDirectory(prefix="bigsmall-studio-rerun-") as directory:
                recording = export_generalized_rerun(samples, Path(directory) / "episode.rrd")
                content = recording.read_bytes()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail="请安装观测依赖后导出 Rerun 文件") from exc
        return Response(
            content=content,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{episode_id}.rrd"'},
        )

    def camera_png(self, camera_id: str) -> Response:
        with self._lock:
            observation = self._observation
            if observation is None:
                raise HTTPException(status_code=404, detail="no observation")
            camera = next(
                (item for item in observation.cameras if item.camera_id == camera_id), None
            )
            if camera is None or camera.rgb_png_base64 is None:
                raise HTTPException(status_code=404, detail="camera frame unavailable")
            raw = base64.b64decode(camera.rgb_png_base64)
            return Response(
                content=raw, media_type="image/png", headers={"Cache-Control": "no-store"}
            )

    def _close_episode(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
        self._observation = None
        self._latest_wrist = V13WristTelemetry()
        self._last_result = None
        self._evaluation = None
        self._physical_metrics = {}
        self._ft_blocks = 0
        self._ft_reason = None
        self._recording.clear()

    def close(self) -> None:
        def close_episode() -> None:
            with self._lock:
                self._close_episode()

        _SCENE_WORKER.submit(close_episode).result()


def register_v13_routes(app: FastAPI, *, stage: SimToRealStage = "simulation") -> V13Console:
    console = V13Console(stage)

    @app.get("/api/v13/scenes")
    def v13_scenes() -> dict[str, Any]:
        return console.catalog()

    @app.post("/api/v13/reset")
    async def v13_reset(request: V13ResetRequest) -> dict[str, Any]:
        try:
            return await _on_scene_worker(partial(console.reset, request))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"场景重置失败: {exc}") from exc

    @app.get("/api/v13/state")
    def v13_state() -> dict[str, Any]:
        return console.state()

    @app.get("/api/v13/wrist-telemetry")
    async def v13_wrist_telemetry(response: Response) -> V13WristTelemetry:
        response.headers["Cache-Control"] = "no-store"
        return console.wrist_telemetry()

    @app.post("/api/v13/step")
    async def v13_step(request: V13StepRequest) -> dict[str, Any]:
        try:
            return await _on_scene_worker(partial(console.step, request))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"场景动作失败: {exc}") from exc

    @app.post("/api/v13/reinstruct")
    async def v13_reinstruct(request: V13ReinstructRequest) -> dict[str, Any]:
        return await _on_scene_worker(partial(console.reinstruct, request))

    @app.post("/api/v13/fault")
    async def v13_fault(request: V13FaultRequest) -> dict[str, Any]:
        return await _on_scene_worker(partial(console.fault, request))

    @app.post("/api/v13/evaluate")
    def v13_evaluate() -> dict[str, Any]:
        return console.evaluate()

    @app.get("/api/v13/export-rerun")
    def v13_export_rerun() -> Response:
        return console.export_rerun()

    @app.get("/api/v13/camera/{camera_id}.png")
    def v13_camera(camera_id: str) -> Response:
        return console.camera_png(camera_id)

    return console
