"""Studio 的本地 REST、WebSocket 和单页应用静态服务。"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from bigsmall_harness.app import EmbodiedApp, HitlDecision, StudioEvent
from bigsmall_harness.app.events import read_session_events
from bigsmall_harness.app.runtime import JogGripper
from bigsmall_harness.app.spec import PlanningMode
from bigsmall_harness.models.gateway import ModelProfile
from bigsmall_harness.studio.session_io import export_session_html, export_session_rerun

_SIMULATION_OPERATIONS = {
    ("GET", "/api/sim/faults"): "read_faults",
    ("POST", "/api/sim/faults"): "apply_faults",
    ("POST", "/api/sim/reset"): "reset_scene",
    ("POST", "/api/v13/fault"): "v13_fault_injection",
}


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class MissionRequest(_RequestModel):
    instruction: str = Field(min_length=1, max_length=4096)
    preempt: bool = False


class SkillRequest(_RequestModel):
    inputs: dict[str, Any] = Field(default_factory=dict)


class EstopRequest(_RequestModel):
    reason: str = Field(default="操作者触发急停", min_length=1, max_length=240)


class ResetEstopRequest(_RequestModel):
    operator_id: str = Field(min_length=1, max_length=100)


class JogRequest(_RequestModel):
    delta_pose: tuple[float, float, float]
    gripper: JogGripper | None = None


class PlanningModeRequest(_RequestModel):
    planning_mode: PlanningMode


class CloudModelConfigRequest(_RequestModel):
    provider: Literal["openai", "openai_compatible"] = "openai_compatible"
    base_url: str = Field(min_length=8, max_length=512)
    model: str = Field(min_length=1, max_length=200)
    api_key: str | None = Field(default=None, max_length=512, repr=False)
    api_key_env: str | None = Field(default="OPENAI_API_KEY", max_length=120)
    supports_vision: bool = True
    timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)
    max_latency_ms: float = Field(default=25000.0, gt=0.0, le=120000.0)
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None


def _same_origin(origin: str | None, host: str | None, scheme: str) -> bool:
    return origin is None or origin == f"{scheme}://{host}"


async def _simulation_json(request: Request, *, allow_empty: bool = False) -> object:
    if allow_empty and not await request.body():
        return {}
    try:
        payload: object = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="请求正文需为有效的 JSON") from exc
    return payload


def create_studio_app(embodied_app: EmbodiedApp, *, static_dir: Path | None = None) -> FastAPI:
    static = (static_dir or Path(__file__).with_name("static")).resolve()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(embodied_app.start)
        try:
            yield
        finally:
            try:
                await asyncio.to_thread(v13_console.close)
            finally:
                await asyncio.to_thread(embodied_app.stop)

    app = FastAPI(title="BIGsmall Web Studio", description="具身应用控制面", lifespan=lifespan)

    @app.middleware("http")
    async def require_same_origin(request: Request, call_next: Any) -> Response:
        path = request.url.path
        prefix = request.scope.get("root_path", "").rstrip("/")
        if prefix and path.startswith(f"{prefix}/"):
            path = path.removeprefix(prefix)
        operation = _SIMULATION_OPERATIONS.get((request.method, path.rstrip("/")))
        if operation is not None:
            # 先按应用发布阶段封锁并审计，之后才接触请求正文或进行同源检查。
            try:
                await asyncio.to_thread(embodied_app.require_simulation, operation)
            except PermissionError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=403)
        if request.method == "POST" and not _same_origin(
            request.headers.get("origin"), request.headers.get("host"), request.url.scheme
        ):
            return JSONResponse({"detail": "请从同源工作站提交操作"}, status_code=403)
        response: Response = await call_next(request)
        return response

    @app.exception_handler(KeyError)
    async def missing(_: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": f"未找到资源 {exc}"}, status_code=404)

    @app.exception_handler(PermissionError)
    async def forbidden(_: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.exception_handler(RuntimeError)
    async def unavailable(_: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ValueError)
    async def invalid(_: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> Response:
        fields = [".".join(map(str, error["loc"])) for error in exc.errors()]
        return JSONResponse({"detail": f"请求参数格式无效（{', '.join(fields)}）"}, status_code=422)

    @app.get("/api/v14/status")
    def v14_status() -> dict[str, Any]:
        state = embodied_app.state()
        return {
            "schema": "v1.4-studio",
            "stage": state.get("stage"),
            "clock_domain": state.get("clock_domain"),
            "hardware_execution_gate": "LOCKED",
            "real_motion_dispatch_enabled": False,
            "evaluation_stage": embodied_app.spec.stage
            if hasattr(embodied_app, "spec")
            else "simulation",
            "cameras": state.get("cameras", []),
            "metrics": state.get("metrics", {}),
            "router": {
                "method": getattr(embodied_app, "v14_router_method", "M8_adaptive_router"),
                "local_autonomy": getattr(embodied_app, "v14_local_autonomy", 0.0),
                "decisions": getattr(embodied_app, "v14_router_log", []),
            },
            "safety_shield_enabled": getattr(embodied_app, "v14_safety_shield_enabled", True),
            "ledger": getattr(embodied_app, "v14_completed_steps", []),
            "api_cost_usd": getattr(embodied_app, "v14_api_cost_usd", 0.0),
        }

    @app.post("/api/v14/fault")
    async def v14_fault(request: Request) -> dict[str, Any]:
        await asyncio.to_thread(embodied_app.require_simulation, "v14_fault_injection")
        data = await _simulation_json(request)
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="故障注入请求需为 JSON 对象")
        return await asyncio.to_thread(embodied_app.apply_simulation_faults, data)

    @app.post("/api/v14/router")
    async def v14_router(request: Request) -> dict[str, Any]:
        data = await _simulation_json(request)
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="路由请求需为 JSON 对象")
        payload = data
        method = str(payload.get("method", "M8_adaptive_router"))
        if method not in {
            "M_edge_local",
            "M7_zs_full",
            "M8_adaptive_router",
            "M2_periodic_b0",
        }:
            raise HTTPException(status_code=422, detail="未知 v1.4 路由模式")
        embodied_app.v14_router_method = method
        return {"accepted": True, "method": method}

    @app.post("/api/v14/shield")
    async def v14_shield(request: Request) -> dict[str, Any]:
        data = await _simulation_json(request)
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="安全盾请求需为 JSON 对象")
        enabled = bool(data.get("enabled", True))
        embodied_app.v14_safety_shield_enabled = enabled
        return {"accepted": True, "safety_shield_enabled": enabled}

    @app.get("/api/v14/metrics")
    def v14_metrics() -> dict[str, Any]:
        return {
            "metrics": embodied_app.motion.metrics(),
            "api_cost_usd": getattr(embodied_app, "v14_api_cost_usd", 0.0),
            "completed_steps": getattr(embodied_app, "v14_completed_steps", []),
        }

    @app.post("/api/v14/contact/{scene_id}")
    async def v14_contact_smoke(scene_id: str) -> dict[str, Any]:
        if scene_id not in {"S-E1", "S-E2", "S-E3"}:
            raise HTTPException(status_code=404, detail="unknown contact-rich scene")
        from bigsmall_harness.envs.generalized.contact_mujoco import ContactMujocoSuite

        suite = ContactMujocoSuite()

        def run() -> dict[str, Any]:
            results = [suite.run(scene_id, seed) for seed in range(5)]  # type: ignore[arg-type]
            return {
                "scene_id": scene_id,
                "successes": sum(1 for item in results if item.success),
                "cases": len(results),
                "results": [item.__dict__ for item in results],
            }

        return await asyncio.to_thread(run)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return embodied_app.driver.health().model_dump(mode="json")

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return embodied_app.state()

    @app.get("/api/sim/faults")
    def simulation_faults() -> dict[str, Any]:
        return embodied_app.simulation_faults()

    @app.post("/api/sim/faults")
    async def apply_simulation_faults(request: Request) -> dict[str, Any]:
        payload = await _simulation_json(request)
        return await asyncio.to_thread(embodied_app.apply_simulation_faults, payload)

    @app.post("/api/sim/reset")
    async def reset_simulation(request: Request) -> dict[str, Any]:
        payload = await _simulation_json(request, allow_empty=True)
        return await asyncio.to_thread(embodied_app.reset_simulation, payload)

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return {**embodied_app.models.check_health(), "planning_mode": embodied_app.planning_mode}

    @app.post("/api/models/mode")
    def set_model_mode(payload: PlanningModeRequest) -> dict[str, PlanningMode]:
        return {"planning_mode": embodied_app.set_planning_mode(payload.planning_mode)}

    @app.post("/api/models/cloud")
    async def configure_cloud_model(payload: CloudModelConfigRequest) -> dict[str, Any]:
        profile = ModelProfile(
            tier="cloud",
            provider=payload.provider,
            base_url=payload.base_url,
            model=payload.model,
            api_key_env=payload.api_key_env,
            timeout_s=payload.timeout_s,
            max_latency_ms=payload.max_latency_ms,
            reasoning_effort=payload.reasoning_effort,
            supports_vision=payload.supports_vision,
        )
        health = await asyncio.to_thread(
            embodied_app.models.configure_cloud, profile, api_key=payload.api_key
        )
        return {**health, "planning_mode": embodied_app.planning_mode}

    @app.post("/api/models/cloud/reset-circuit")
    async def reset_cloud_circuit() -> dict[str, Any]:
        health = await asyncio.to_thread(embodied_app.models.reset_cloud_circuit)
        return {**health, "planning_mode": embodied_app.planning_mode}

    @app.post("/api/models/cloud/clear")
    async def clear_cloud_model() -> dict[str, Any]:
        health = await asyncio.to_thread(embodied_app.models.clear_cloud)
        return {**health, "planning_mode": embodied_app.planning_mode}

    @app.get("/api/camera/{camera_id}/latest.png")
    def camera(camera_id: str, seq: int | None = None) -> FileResponse:
        path = embodied_app.motion.camera_frame(camera_id, seq)
        frames = embodied_app.events.session_dir.resolve() / "frames"
        if path is None or not path.resolve().is_relative_to(frames) or not path.is_file():
            raise HTTPException(status_code=404, detail="此相机暂无所请求的在线 PNG 帧")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/missions", status_code=202)
    def submit(payload: MissionRequest) -> dict[str, Any]:
        return embodied_app.submit_mission(payload.instruction, preempt=payload.preempt).model_dump(
            mode="json"
        )

    @app.get("/api/missions")
    def missions() -> dict[str, Any]:
        return {
            "missions": [
                record.model_dump(mode="json") for record in embodied_app.missions.records()
            ]
        }

    @app.post("/api/missions/{mission_id}/{operation}")
    def mission_operation(
        mission_id: str, operation: Literal["pause", "resume", "cancel"]
    ) -> dict[str, Any]:
        manager = embodied_app.missions
        action = {"pause": manager.pause, "resume": manager.resume, "cancel": manager.cancel}[
            operation
        ]
        result = action(mission_id)
        embodied_app.hitl.wake()
        return result.model_dump(mode="json")

    @app.post("/api/hitl/{request_id}/resolve")
    def resolve_hitl(request_id: str, payload: HitlDecision) -> dict[str, Any]:
        return embodied_app.hitl.resolve(request_id, payload).model_dump(mode="json")

    @app.post("/api/estop")
    def estop(payload: EstopRequest) -> dict[str, Any]:
        embodied_app.trigger_estop(payload.reason)
        return health()

    @app.post("/api/estop/reset")
    def reset_estop(payload: ResetEstopRequest) -> dict[str, Any]:
        embodied_app.reset_estop(payload.operator_id)
        return health()

    @app.post("/api/jog")
    def jog(payload: JogRequest) -> dict[str, Any]:
        feedback = embodied_app.manual_jog(payload.delta_pose, payload.gripper)
        return feedback.model_dump(mode="json", exclude={"observation"})

    @app.get("/api/skills")
    def skills() -> dict[str, Any]:
        return {
            "skills": [
                {
                    field: value
                    for field, value in asdict(spec).items()
                    if field != "input_schema_overrides"
                }
                for spec in embodied_app.skill_specs()
            ]
        }

    @app.post("/api/skills/{skill_name}/invoke", status_code=202)
    def invoke_skill(skill_name: str, payload: SkillRequest) -> dict[str, Any]:
        return embodied_app.invoke_skill(skill_name, payload.inputs).model_dump(mode="json")

    @app.get("/api/drivers")
    def drivers() -> dict[str, Any]:
        active = embodied_app.driver.capabilities()
        return {
            "drivers": [
                active.model_dump(mode="json") if name == active.driver_id else {"driver_id": name}
                for name in embodied_app.drivers.names()
            ]
        }

    @app.get("/api/policies")
    def policies() -> dict[str, Any]:
        return {"policies": embodied_app.policy_status()}

    def session_file(session_id: str) -> Path:
        root = embodied_app.spec.session_root.resolve()
        if len(session_id) != 32 or any(char not in "0123456789abcdef" for char in session_id):
            raise KeyError(session_id)
        path = (root / session_id / "events.jsonl").resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise KeyError(session_id)
        return path

    @app.get("/api/sessions")
    def sessions() -> dict[str, Any]:
        records = []
        for path in embodied_app.spec.session_root.glob("*/events.jsonl"):
            try:
                info = session_file(path.parent.name).stat()
            except KeyError:
                continue
            records.append(
                {
                    "session_id": path.parent.name,
                    "modified_at_s": info.st_mtime,
                    "active": path.parent.name == embodied_app.events.session_id,
                }
            )
        return {
            "sessions": sorted(records, key=lambda item: float(item["modified_at_s"]), reverse=True)
        }

    @app.get("/api/sessions/{session_id}/events")
    def events(session_id: str) -> dict[str, Any]:
        return {
            "events": [
                event.model_dump(mode="json")
                for event in read_session_events(session_file(session_id))
            ]
        }

    @app.get("/api/sessions/{session_id}/inspect")
    def inspect(session_id: str) -> dict[str, Any]:
        from bigsmall_harness.replay.session_replay import inspect_session

        result = inspect_session(session_file(session_id).parent)
        return {key: value for key, value in result.items() if key != "timeline"}

    @app.post("/api/sessions/{session_id}/sim-repro")
    def sim_repro(session_id: str) -> dict[str, Any]:
        from bigsmall_harness.replay.session_replay import reproduce_session

        result = reproduce_session(
            session_file(session_id).parent,
            embodied_app.spec.session_root,
            app_spec=embodied_app.spec,
        )
        embodied_app.events.publish(
            "replay_completed",
            {"source_session_id": session_id, "session_id": result["session_id"]},
        )
        return result

    def export_directory(session_id: str) -> tuple[Path, Path]:
        path = session_file(session_id)
        root = (path.parent / "exports").resolve()
        if not root.is_relative_to(path.parent) or root == path.parent:
            raise HTTPException(status_code=409, detail="会话导出目录无效")
        directory = root / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        return path, directory

    @app.post("/api/sessions/{session_id}/export-lerobot")
    def export_dataset(session_id: str) -> FileResponse:
        from bigsmall_harness.replay.lerobot_export import export_lerobot

        source, work = export_directory(session_id)
        try:
            with TemporaryDirectory(prefix="bigsmall-lerobot-") as scratch:
                dataset = export_lerobot([source.parent], Path(scratch) / "dataset")
                result = shutil.make_archive(str(work / "lerobot"), "zip", root_dir=dataset)
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise
        return FileResponse(
            result, filename=f"bigsmall-{session_id}-lerobot.zip", media_type="application/zip"
        )

    @app.post("/api/sessions/{session_id}/reflect")
    def reflect(session_id: str) -> FileResponse:
        from bigsmall_harness.replay.reflection import write_reflection

        source, work = export_directory(session_id)
        try:
            result = work / "reflection.md"
            with TemporaryDirectory(prefix="bigsmall-reflection-") as scratch:
                report = write_reflection([source.parent], Path(scratch) / "reflection.md")
                shutil.copyfile(report, result)
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise
        return FileResponse(
            result, filename=f"bigsmall-{session_id}-reflection.md", media_type="text/markdown"
        )

    @app.post("/api/sessions/{session_id}/export-rerun")
    def rerun(session_id: str) -> FileResponse:
        path, work = export_directory(session_id)
        try:
            result = export_session_rerun(path, work / "session.rrd")
        except ImportError as exc:
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(status_code=503, detail="请安装观测依赖后导出 Rerun 文件") from exc
        return FileResponse(
            result, filename=f"bigsmall-{session_id}.rrd", media_type="application/octet-stream"
        )

    @app.post("/api/sessions/{session_id}/export-html")
    def export_html(session_id: str) -> FileResponse:
        path, work = export_directory(session_id)
        result = export_session_html(path, work / "session.html")
        return FileResponse(result, filename=f"bigsmall-{session_id}.html", media_type="text/html")

    @app.websocket("/ws/events")
    async def stream(socket: WebSocket, since: int | None = None) -> None:
        scheme = "https" if socket.url.scheme == "wss" else "http"
        if not _same_origin(socket.headers.get("origin"), socket.headers.get("host"), scheme):
            await socket.close(1008)
            return
        await socket.accept()
        bus = embodied_app.events
        cursor = bus.sequence if since is None else min(max(since, 0), bus.sequence)
        greeting = StudioEvent(session_id=bus.session_id, sequence=cursor, type="studio_connected")
        await socket.send_json(greeting.model_dump(mode="json"))
        try:
            while True:
                for event in await bus.async_since(cursor):
                    await socket.send_json(event.model_dump(mode="json"))
                    cursor = event.sequence
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=0.05)
                    if message.get("type") == "websocket.disconnect":
                        break
                except TimeoutError:
                    pass
        except WebSocketDisconnect:
            return

    from bigsmall_harness.studio.v13_console import register_v13_routes

    v13_console = register_v13_routes(app, stage=embodied_app.spec.stage)

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="此接口不存在")
        requested = (static / path).resolve()
        if not requested.is_relative_to(static):
            raise HTTPException(status_code=404, detail="此文件不存在")
        if requested.is_file():
            return FileResponse(requested)
        if path.startswith("assets/"):
            raise HTTPException(status_code=404, detail="此静态资源不存在")
        index = static / "index.html"
        if not index.is_file():
            raise HTTPException(status_code=503, detail="请在 studio-web 构建前端后重试")
        return FileResponse(index)

    return app
