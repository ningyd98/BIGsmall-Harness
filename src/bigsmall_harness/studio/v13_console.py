"""v1.3 Core 9 泛化场景控制台后端（按需创建 MuJoCo 适配器）。"""

from __future__ import annotations

import base64
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from bigsmall_harness.schemas.scene_spec import CORE_SCENE_IDS


class V13ResetRequest(BaseModel):
    scene_id: str = "S-A1"
    seed: int = Field(default=2026128100, ge=0)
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


class V13Console:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._adapter: Any = None
        self._observation: Any = None
        self._last_result: Any = None
        self._running = False

    def _require_adapter(self) -> Any:
        if self._adapter is None:
            raise HTTPException(status_code=409, detail="请先选择并重置场景")
        return self._adapter

    def catalog(self) -> dict[str, Any]:
        return {
            "suite_id": "core9-v1",
            "scenes": [
                {
                    "scene_id": scene_id,
                    "family": "dual_arm" if scene_id.startswith("S-D") else "single_arm",
                    "cameras": (
                        ["overhead_rgbd", "left_wrist_rgb", "right_wrist_rgb"]
                        if scene_id.startswith("S-D")
                        else ["overhead_rgbd", "wrist_rgb"]
                    ),
                }
                for scene_id in CORE_SCENE_IDS
            ],
            "ood_dimensions": ["OOD-1", "OOD-2", "OOD-3", "OOD-4"],
            "safety": {
                "real_motion_dispatch_enabled": False,
                "hardware_execution_gate": "LOCKED",
            },
        }

    def reset(self, request: V13ResetRequest) -> dict[str, Any]:
        with self._lock:
            if self._adapter is not None:
                self._adapter.close()
            from bigsmall_harness.envs.generalized_mujoco.adapter import (
                GeneralizedMujocoAdapter,
            )

            self._adapter = GeneralizedMujocoAdapter(
                ood_mode=request.ood_mode,
                ood_language_variant=request.language_variant,
            )
            self._observation = self._adapter.start_episode(
                task_id=request.scene_id,
                seed=request.seed,
                episode_id=f"studio-v13-{request.scene_id}-{request.seed}",
            )
            self._last_result = None
            return self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        if self._observation is None:
            return {"observation": None}
        observation = self._observation
        return {
            "observation_id": observation.observation_id,
            "episode_id": observation.episode_id,
            "sim_time_s": observation.sim_time_s,
            "scene_id": observation.metadata.get("scene_id"),
            "scene_variant": observation.metadata.get("scene_variant"),
            "instruction": observation.metadata.get("instruction"),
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

    def step(self, request: V13StepRequest) -> dict[str, Any]:
        with self._lock:
            adapter = self._require_adapter()
            from bigsmall_harness.schemas import ActionPayload

            action = ActionPayload(
                action_id=f"studio-{request.skill.lower()}",
                kind="skill",
                skill_name=request.skill,
                arm=request.arm,
                params=request.params,
            )
            feedback = adapter.step(action)
            self._observation = feedback.observation or self._observation
            self._last_result = {
                "accepted": feedback.accepted,
                "done": feedback.done,
                "message": feedback.message,
                "error_code": feedback.error_code,
                "details": feedback.details,
            }
            return self._snapshot()

    def reinstruct(self, request: V13ReinstructRequest) -> dict[str, Any]:
        with self._lock:
            adapter = self._require_adapter()
            from bigsmall_harness.schemas import ActionPayload

            feedback = adapter.step(
                ActionPayload(
                    action_id="studio-reinstruct",
                    kind="skill",
                    skill_name="REINSTRUCT",
                    params={"instruction": request.instruction},
                )
            )
            self._observation = feedback.observation or self._observation
            self._last_result = {
                "accepted": feedback.accepted,
                "message": feedback.message,
            }
            return self._snapshot()

    def fault(self, request: V13FaultRequest) -> dict[str, Any]:
        with self._lock:
            adapter = self._require_adapter()
            result = adapter.query(
                "inject_fault",
                {"fault_type": request.fault_type, "parameters": request.parameters},
            )
            self._observation = adapter.observe()
            return {"result": result, "state": self._snapshot()}

    def evaluate(self) -> dict[str, Any]:
        with self._lock:
            adapter = self._require_adapter()
            evaluation = adapter.evaluate_offline()
            return {
                "physical_success": evaluation.physical_success,
                "score": evaluation.score,
                "safety_violation": evaluation.safety_violation,
                "failure_reason": evaluation.failure_reason,
                "native_metrics": evaluation.native_metrics,
            }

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
            return Response(content=raw, media_type="image/png")

    def close(self) -> None:
        with self._lock:
            if self._adapter is not None:
                self._adapter.close()
                self._adapter = None


def register_v13_routes(app: FastAPI) -> V13Console:
    console = V13Console()

    @app.get("/api/v13/scenes")
    def v13_scenes() -> dict[str, Any]:
        return console.catalog()

    @app.post("/api/v13/reset")
    def v13_reset(request: V13ResetRequest) -> dict[str, Any]:
        try:
            return console.reset(request)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"场景重置失败: {exc}") from exc

    @app.get("/api/v13/state")
    def v13_state() -> dict[str, Any]:
        return console.state()

    @app.post("/api/v13/step")
    def v13_step(request: V13StepRequest) -> dict[str, Any]:
        try:
            return console.step(request)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"场景动作失败: {exc}") from exc

    @app.post("/api/v13/reinstruct")
    def v13_reinstruct(request: V13ReinstructRequest) -> dict[str, Any]:
        return console.reinstruct(request)

    @app.post("/api/v13/fault")
    def v13_fault(request: V13FaultRequest) -> dict[str, Any]:
        return console.fault(request)

    @app.post("/api/v13/evaluate")
    def v13_evaluate() -> dict[str, Any]:
        return console.evaluate()

    @app.get("/api/v13/camera/{camera_id}.png")
    def v13_camera(camera_id: str) -> Response:
        return console.camera_png(camera_id)

    return console
