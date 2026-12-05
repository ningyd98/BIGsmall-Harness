from __future__ import annotations

import io
import json
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Any

import httpx
import pytest
from PIL import Image

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.drivers import EnvAdapterDriver

_INSTRUCTION = "麻烦先巡视桌面辨认方块的位置，随后把它捡起，安放在绿框内。"
_PICK_STEPS = ["scan_workspace", "locate_object", "approach_grasp", "grasp", "transport_and_place"]


@contextmanager
def _serve(app: EmbodiedApp) -> Iterator[tuple[httpx.Client, str]]:
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    from bigsmall_harness.studio.server import create_studio_app

    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("当前环境无法绑定本机端口")
        url = f"127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(create_studio_app(app), log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 30
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.025)
            assert server.started, "真实 MuJoCo Studio 未能启动"
            with httpx.Client(base_url=f"http://{url}", trust_env=False, timeout=30) as client:
                yield client, f"ws://{url}/ws/events?since=0"
        finally:
            server.should_exit = True
            thread.join(15)
            assert not thread.is_alive(), "Studio 未正常关闭"


def _post(client: httpx.Client, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post(path, json=payload)
    assert response.is_success, (path, response.status_code, response.text)
    return response.json()


def _workstation(tmp_path: Path, *, disturbed: bool) -> EmbodiedApp:
    repo = Path(__file__).parents[1]
    if not (repo.parent / "BIGsmall" / ".venv/bin/python").is_file():
        pytest.skip("缺少同级 BIGsmall 的 MuJoCo EGL 环境")
    sample = repo / "apps/tabletop_arm_workstation"
    spec = AppSpec.from_yaml(sample / "app.yaml", profile=sample / "profiles/mujoco_franka.yaml")
    assert not any(word in _INSTRUCTION for route in spec.mission_routes for word in route.keywords)
    (profile,) = [m for m in spec.models if m.tier == "edge"]
    local = profile.model_copy(update={"base_url": "http://127.0.0.1:11434"})
    try:
        with httpx.Client(trust_env=False, timeout=1) as client:
            available = client.get(f"{local.base_url}/api/tags")
            available.raise_for_status()
    except httpx.HTTPError:
        pytest.skip("本机 Ollama 未就绪")
    assert profile.model in {item["name"] for item in available.json()["models"]}
    if disturbed:
        spec = spec.model_copy(
            update={
                "hitl": spec.hitl.model_copy(
                    update={"require_all_actions": True, "autonomous_skills": ()}
                ),
                "middleware": spec.middleware.model_copy(
                    update={"approval_simulation_hold_s": 0.36}
                ),
            }
        )
    spec = spec.model_copy(update={"session_root": tmp_path, "models": (local,)})
    return EmbodiedApp(spec, source_path=sample / "app.yaml")


@pytest.mark.bigsmall_mujoco
@pytest.mark.ollama_live
@pytest.mark.parametrize("disturbed", [False, True], ids=["自然语言真实抓放", "在线故障与恢复"])
def test_studio_mujoco_ollama_physical_pick_place(tmp_path: Path, disturbed: bool) -> None:
    websocket = pytest.importorskip("websockets.sync.client")
    app = _workstation(tmp_path, disturbed=disturbed)
    with (
        _serve(app) as (client, socket_url),
        websocket.connect(socket_url, open_timeout=10) as stream,
    ):
        assert json.loads(stream.recv(timeout=5))["type"] == "studio_connected"
        assert 'lang="zh-CN"' in client.get("/").raise_for_status().text
        initial = client.get("/api/state").raise_for_status().json()
        assert initial["driver"]["driver_id"] == "bigsmall_franka"
        reset = _post(client, "/api/sim/reset", {"seed": app.spec.driver.seed})
        assert reset["frame_seq"] > initial["frame_seq"]
        camera = client.get(f"/api/camera/overhead_rgbd/latest.png?seq={reset['frame_seq']}")
        assert camera.raise_for_status().headers["cache-control"] == "no-store"
        assert camera.headers["content-type"] == "image/png"
        assert Image.open(io.BytesIO(camera.content)).size == (320, 240)
        models = client.get("/api/models").raise_for_status().json()
        assert models["planning_mode"] == "llm_first"
        assert models["profiles"][0]["available"] is True
        assert client.get("/api/sim/faults").raise_for_status().json()["history"] == []
        assert client.get("/api/missions").raise_for_status().json()["missions"] == []

        if disturbed:
            _post(client, "/api/sim/faults", {"network_rtt_ms": 300})
        start = monotonic()
        mission_id = _post(client, "/api/missions", {"instruction": _INSTRUCTION})["mission_id"]
        injected = False
        approved: set[str] = set()
        deadline = start + 120
        while monotonic() < deadline:
            state = client.get("/api/state").raise_for_status().json()
            status = next(m for m in state["missions"] if m["mission_id"] == mission_id)
            if status["status"] in {"SUCCEEDED", "FAILED", "CANCELLED", "ESTOPPED"}:
                break
            for request in state["pending_hitl"]:
                request_id = request["request_id"]
                if request_id in approved:
                    continue
                if disturbed and not injected and request["action"]["skill_name"] == "APPROACH":
                    result = _post(
                        client,
                        "/api/sim/faults",
                        {
                            "network_rtt_ms": 300,
                            "fault_type": "TARGET_MOTION",
                            "parameters": {"speed_m_s": 0.025, "direction_y": 1, "duration_s": 0.4},
                        },
                    )
                    assert result["network_rtt_ms"] == 300
                    assert client.post("/api/sim/reset", json={}).status_code == 409
                    injected = True
                _post(
                    client,
                    f"/api/hitl/{request_id}/resolve",
                    {"decision": "approve", "operator_id": "仿真验收"},
                )
                approved.add(request_id)
            sleep(0.035)
        else:
            pytest.fail("Studio 任务未在验收时限内完成")

        assert status["status"] == "SUCCEEDED", (status, app.motion.metrics())
        wall_s = monotonic() - start
        events = []
        while True:
            event = json.loads(stream.recv(timeout=10))
            events.append(event)
            if (
                event["type"] == "mission_status"
                and event["mission_id"] == mission_id
                and event["payload"]["status"] == "SUCCEEDED"
            ):
                break
        mission_events = [e for e in events if e["mission_id"] == mission_id]
        (plan,) = [e["payload"] for e in mission_events if e["type"] == "mission_plan"]
        assert plan["planner_source"] == "edge_llm"
        assert any("\u3400" <= char <= "\u9fff" for char in plan["reasoning_summary"])
        assert [step["skill_name"] for step in plan["steps"]] == _PICK_STEPS
        assert state["metrics"]["g4"]["completed_resubmissions"] == 0
        assert (
            sorted(
                {e["payload"]["frame_seq"] for e in events if e["type"] == "camera_frame_updated"}
            )[-1]
            > reset["frame_seq"]
        )
        safety_violations = sum(
            e["payload"]["safety_violation"]
            for e in mission_events
            if e["type"] == "action_feedback"
        )
        assert safety_violations == 0
        metrics = state["metrics"]
        report: dict[str, Any] = {
            "场景": "在线故障与恢复" if disturbed else "自然语言真实抓放",
            "指令": _INSTRUCTION,
            "墙钟秒": round(wall_s, 3),
            "仿真秒": metrics["world_time_s"] - initial["world_state"]["timestamp_s"],
            "安全违例": safety_violations,
            "已完成动作重发": metrics["g4"]["completed_resubmissions"],
            "G3 拦截": metrics["g3_rejections"],
            **plan,
        }
        if disturbed:
            assert injected
            (fault,) = [
                e
                for e in events
                if e["type"] == "fault_injected" and e["payload"]["fault_type"] == "TARGET_MOTION"
            ]
            rejected = [
                e
                for e in mission_events
                if e["type"] == "g3_sample" and not e["payload"]["accepted"]
            ]
            assert (
                rejected
                and "completion_bound_exceeds_tolerance" in rejected[0]["payload"]["reasons"]
            )
            moving_frames = [
                e["payload"]["world_state"]
                for e in mission_events
                if e["type"] == "observation"
                and fault["sequence"] < e["sequence"] < rejected[0]["sequence"]
            ]
            speed_y = max(frame["entities"]["target"]["velocity_m_s"][1] for frame in moving_frames)
            assert speed_y > 0.008
            assert any(
                e["type"] == "observation"
                and e["sequence"] > rejected[0]["sequence"]
                and e["payload"]["observation_id"] != rejected[0]["payload"]["observation_id"]
                for e in mission_events
            )
            assert any(
                e["type"] == "g4_recovery" and e["payload"]["mode"] == "LOCAL_BOUNDED"
                for e in mission_events
            )
            actual_rtt = [
                e["payload"]["network_rtt_ms"]
                for e in mission_events
                if e["type"] == "model_accounting"
            ]
            assert actual_rtt and 220 <= actual_rtt[0] <= 500
            report.update(
                {
                    "在线 +Y 米每秒": speed_y,
                    "网络等待毫秒": actual_rtt,
                    "G4 局部恢复": metrics["g4"]["local_recoveries"],
                    "拦截上界米": rejected[0]["payload"]["bound_m"],
                }
            )
        assert isinstance(app.driver, EnvAdapterDriver)
        verdict = app.driver._finish_benchmark_episode()
        assert verdict.physical_success and not verdict.safety_violation
        print(
            json.dumps(
                {**report, "离线物理成功": verdict.physical_success, **verdict.native_metrics},
                ensure_ascii=False,
            )
        )
