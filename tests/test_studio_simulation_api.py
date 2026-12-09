"""验证 Studio 仿真控制、公开规划状态与相机实时事件。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.drivers import DriverRegistry
from bigsmall_harness.models import ModelGateway

_APP = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"
_FAULTS_PATH = "/api/sim/faults"
_RESET_PATH = "/api/sim/reset"
_MOVE_TARGET = {
    "fault_type": "TARGET_MOTION",
    "parameters": {"speed_m_s": 0.03, "direction_y": 1, "duration_s": 0.2},
}


@pytest.fixture
def studio_client():
    test_client = pytest.importorskip("fastapi.testclient").TestClient
    from bigsmall_harness.studio.server import create_studio_app

    def open_client(app: EmbodiedApp, **options: Any):
        return test_client(create_studio_app(app), **options)

    return open_client


@pytest.fixture
def tabletop_app(tmp_path: Path) -> EmbodiedApp:
    spec = AppSpec.from_yaml(_APP)
    spec = spec.model_copy(
        update={"session_root": tmp_path, "skills": (*spec.skills, "hold_position")}
    )
    return EmbodiedApp(spec, source_path=_APP)


@pytest.mark.parametrize("stage", ["dry_run", "shadow", "supervised", "guarded_auto"])
def test_non_simulation_operations_are_audited_before_body_and_origin_validation(
    stage: str, tmp_path: Path, studio_client
) -> None:
    spec = AppSpec.model_validate({"stage": stage, "session_root": tmp_path})
    # 使用发报阶段为 simulation 的替身验证应用声明优先，无须开启真机权限。
    driver = DriverRegistry(discover=False).create("fake_arm", stage="simulation")
    app = EmbodiedApp(spec, driver=driver)
    client = studio_client(app)
    before = app.events.sequence

    responses = [
        client.get(_FAULTS_PATH),
        client.post(_FAULTS_PATH, json=_MOVE_TARGET),
        client.post(_RESET_PATH, json={"seed": 8}),
        client.post(_FAULTS_PATH, content=b"{"),
        client.post(_RESET_PATH, content=b"[", headers={"origin": "https://other.invalid"}),
    ]

    for response in responses:
        assert response.status_code == 403
        assert response.json() == {"detail": "故障注入仅允许在 simulation 阶段使用"}
    audit = app.events.since(before)
    assert len(audit) == len(responses)
    assert all(event.type == "sim_operation_blocked" for event in audit)
    assert [event.payload["operation"] for event in audit] == [
        "read_faults",
        "apply_faults",
        "reset_scene",
        "apply_faults",
        "reset_scene",
    ]
    assert all(event.payload["stage"] == stage for event in audit)
    assert driver.health().connected is False


def test_studio_mount_path_preserves_non_simulation_guard(tmp_path: Path, studio_client) -> None:
    app = EmbodiedApp(AppSpec(stage="shadow", session_root=tmp_path))
    client = studio_client(app, root_path="/workbench")
    result = client.post(
        "/workbench/api/sim/reset", content=b"{", headers={"origin": "https://other.invalid"}
    )
    assert result.status_code == 403
    assert result.json() == {"detail": "故障注入仅允许在 simulation 阶段使用"}
    assert [event.type for event in app.events.since(0)] == ["sim_operation_blocked"]


@pytest.mark.parametrize(
    "payload",
    [
        {"network_rtt_ms": 2001},
        {"network_loss_rate": 0.31},
        {"pause_world_during_thinking": "true"},
        {"fault_type": "EMERGENCY_STOP"},
        {"network_rtt_ms": 300, "fault_type": "TARGET_MOTION", "parameters": {"speed_m_s": -1}},
        {"fault_type": "CAMERA_NOISE", "parameters": {"invalid_depth_fraction": 0.9}},
    ],
)
def test_invalid_fault_requests_leave_configuration_unchanged(
    payload: dict[str, Any], tabletop_app: EmbodiedApp, studio_client
) -> None:
    with studio_client(tabletop_app) as client:
        initial = client.get(_FAULTS_PATH)
        assert initial.status_code == 200
        invalid = client.post(_FAULTS_PATH, json=payload)
        assert invalid.status_code == 422
        assert client.get(_FAULTS_PATH).json() == initial.json()
        assert not any(event.type == "fault_injected" for event in tabletop_app.events.since(0))


def test_simulator_rejects_cross_origin_and_malformed_posts(
    tabletop_app: EmbodiedApp, studio_client
) -> None:
    with studio_client(tabletop_app) as client:
        initial = client.get(_FAULTS_PATH).json()
        for path, payload in ((_FAULTS_PATH, _MOVE_TARGET), (_RESET_PATH, {"seed": 3})):
            rejected = client.post(path, json=payload, headers={"origin": "https://other.invalid"})
            assert rejected.status_code == 403
            assert rejected.json()["detail"] == "请从同源工作站提交操作"
            malformed = client.post(path, content=b"{")
            assert malformed.status_code == 422
        assert client.get(_FAULTS_PATH).json() == initial


def test_fault_api_moves_target_and_exposes_parameters_only_in_fault_records(
    tabletop_app: EmbodiedApp, studio_client
) -> None:
    with studio_client(tabletop_app) as client:
        before = client.get("/api/state").json()["world_state"]
        before_y = before["entities"]["target"]["position_m"][1]
        response = client.post(
            _FAULTS_PATH,
            json={"network_rtt_ms": 300, "pause_world_during_thinking": True, **_MOVE_TARGET},
            headers={"origin": "http://testserver"},
        )
        assert response.status_code == 200, response.text
        updated = response.json()
        assert updated["network_rtt_ms"] == 300
        assert updated["pause_world_during_thinking"] is True
        assert any(item.get("fault_type") == "TARGET_MOTION" for item in updated["history"])
        assert client.get(_FAULTS_PATH).json() == updated

        task = client.post("/api/missions", json={"instruction": "保持姿态"})
        assert task.status_code == 202
        mission_id = task.json()["mission_id"]
        assert tabletop_app.missions.wait(mission_id, 3).status == "SUCCEEDED"
        missions = client.get("/api/missions")
        assert missions.status_code == 200
        assert missions.json()["missions"][0]["mission_id"] == mission_id
        current = client.get("/api/state").json()["world_state"]
        assert current["timestamp_s"] > before["timestamp_s"]
        assert current["entities"]["target"]["position_m"][1] > before_y
        assert "TARGET_MOTION" not in json.dumps(current)
        assert "speed_m_s" not in json.dumps(current)

        fault_events = [
            event for event in tabletop_app.events.since(0) if event.type == "fault_injected"
        ]
        assert any(event.payload.get("fault_type") == "TARGET_MOTION" for event in fault_events)


def test_reset_restores_initial_fault_settings_and_announces_new_png(
    tabletop_app: EmbodiedApp, studio_client
) -> None:
    with studio_client(tabletop_app) as client:
        original = client.get(_FAULTS_PATH).json()
        initial = client.get("/api/state").json()["cameras"][0]
        camera_url = f"/api/camera/{initial['camera_id']}/latest.png"
        assert client.post(_FAULTS_PATH, json={"network_loss_rate": 0.3}).status_code == 200
        scan = client.post("/api/missions", json={"instruction": "扫描工作台"}).json()
        assert tabletop_app.missions.wait(scan["mission_id"], 3).status == "SUCCEEDED"
        assert client.get("/api/state").json()["metrics"]["g4"]["committed_steps"] == ["scan"]
        before = client.get(camera_url, params={"seq": initial["frame_seq"]})
        assert before.headers["cache-control"] == "no-store"
        cursor = tabletop_app.events.sequence

        with client.websocket_connect(f"/ws/events?since={cursor}") as socket:
            assert socket.receive_json()["type"] == "studio_connected"
            reset = client.post(_RESET_PATH, json={"seed": 4})
            assert reset.status_code == 200, reset.text
            assert reset.json()["seed"] == 4
            sequence = reset.json()["frame_seq"]
            assert sequence > initial["frame_seq"]
            messages = [socket.receive_json() for _ in range(tabletop_app.events.sequence - cursor)]

        assert any(event["type"] == "scene_reset" for event in messages)
        assert any(
            event["type"] == "camera_frame_updated" and event["payload"]["frame_seq"] == sequence
            for event in messages
        )
        state = client.get("/api/state").json()
        assert state["metrics"]["g4"]["committed_steps"] == []
        assert state["cameras"][0]["frame_seq"] == sequence
        assert client.get(_FAULTS_PATH).json() == original
        png = client.get(camera_url, params={"seq": sequence})
        assert png.headers["cache-control"] == "no-store"
        assert png.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert png.content != before.content
        assert client.get(camera_url).content == png.content
        assert (
            client.get(camera_url, params={"seq": initial["frame_seq"]}).content == before.content
        )

        assert client.post(_RESET_PATH).status_code == 200


def test_model_health_and_mode_api_use_runtime_and_broadcast_once(
    tmp_path: Path, studio_client
) -> None:
    spec = AppSpec.model_validate(
        {
            "session_root": tmp_path,
            "models": [
                {
                    "tier": "cloud",
                    "provider": "openai_compatible",
                    "base_url": "https://cloud.test/v1",
                    "model": "云模型",
                },
                {
                    "tier": "edge",
                    "provider": "ollama",
                    "base_url": "http://edge.test",
                    "model": "edge-model:v1",
                },
            ],
        }
    )
    app = EmbodiedApp(spec)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "edge-model:v1"}]})
        return httpx.Response(503)

    app.models = ModelGateway(spec.models, transport=httpx.MockTransport(respond))
    with studio_client(app) as client:
        response = client.get("/api/models")
        assert response.status_code == 200
        models = response.json()
        assert models["planning_mode"] == "routes_first"
        assert models["cloud_degraded"] is False
        assert models["consecutive_timeouts"] == 0
        profiles = {profile["tier"]: profile for profile in models["profiles"]}
        assert profiles["cloud"]["available"] is False
        assert profiles["edge"]["available"] is True

        assert client.post("/api/models/mode", json={"planning_mode": "invalid"}).status_code == 422
        for _ in range(2):
            changed = client.post("/api/models/mode", json={"planning_mode": "edge_only"})
            assert changed.status_code == 200
            assert changed.json()["planning_mode"] == "edge_only"
        assert client.get("/api/models").json()["planning_mode"] == "edge_only"
        changes = [event for event in app.events.since(0) if event.type == "planner_mode_changed"]
        assert [event.payload["planning_mode"] for event in changes] == ["edge_only"]


def test_v14_contact_smoke_route(studio_client) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp

    app = EmbodiedApp(AppSpec())
    with studio_client(app) as client:
        response = client.post("/api/v14/contact/S-E1", json={})
        assert response.status_code == 200
        payload = response.json()
        assert payload["scene_id"] == "S-E1"
        assert payload["cases"] == 5
        assert payload["successes"] == 5
        assert client.post("/api/v14/contact/S-X", json={}).status_code == 404
