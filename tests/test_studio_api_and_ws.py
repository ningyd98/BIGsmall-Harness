from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

import pytest
from PIL import Image


def test_studio_serves_state_camera_missions_and_websocket(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from bigsmall_harness.app import AppSpec, EmbodiedApp
    from bigsmall_harness.studio.server import create_studio_app

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text('<html lang="zh-CN">控制台</html>', encoding="utf-8")
    app = EmbodiedApp(AppSpec.model_validate({"session_root": tmp_path / "sessions"}))

    with TestClient(create_studio_app(app, static_dir=static)) as client:
        assert "控制台" in client.get("/").text
        assert client.get("/api/health").json()["connected"] is True
        state = client.get("/api/state").json()
        assert state["stage"] == "simulation"
        camera_id = state["cameras"][0]["camera_id"]
        frame = client.get(f"/api/camera/{camera_id}/latest.png")
        assert frame.headers["content-type"] == "image/png"
        with Image.open(BytesIO(frame.content)) as image:
            assert image.format == "PNG"
            image.verify()

        with client.websocket_connect("/ws/events") as ws:
            assert ws.receive_json()["type"] == "studio_connected"
            response = client.post("/api/missions", json={"instruction": "保持姿态"})
            assert response.status_code == 202
            mission_id = response.json()["mission_id"]
            assert app.missions.wait(mission_id, 3).status == "SUCCEEDED"
            for _ in range(30):
                event = ws.receive_json()
                if event["type"] == "mission_status" and event["payload"]["status"] == "SUCCEEDED":
                    assert event["mission_id"] == mission_id
                    break
            else:
                pytest.fail("未收到任务完成事件")

        blocked = client.post("/api/jog", json={"delta_pose": [0.9, 0, 0]}).json()
        assert blocked["accepted"] is False
        assert client.post("/api/estop", json={"reason": "联调"}).status_code == 200
        assert client.get("/api/state").json()["health"]["estop_active"]
        assert client.post("/api/estop/reset", json={"operator_id": "测试员"}).status_code == 200
        assert not client.get("/api/state").json()["health"]["estop_active"]
        sessions = client.get("/api/sessions").json()["sessions"]
        events = client.get(f"/api/sessions/{sessions[0]['session_id']}/events").json()["events"]
        assert any(event["type"] == "safety_blocked" for event in events)
        exported = client.post(f"/api/sessions/{sessions[0]['session_id']}/export-html")
        assert exported.status_code == 200
        assert "会话回放" in exported.text


def test_studio_hitl_approval_and_cancellation(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from bigsmall_harness.app import AppSpec, EmbodiedApp
    from bigsmall_harness.studio.server import create_studio_app

    app = EmbodiedApp(
        AppSpec.model_validate(
            {
                "session_root": tmp_path,
                "hitl": {"require_all_actions": True, "timeout_s": 3},
            }
        )
    )
    with TestClient(create_studio_app(app)) as client:
        for decision, expected in (("approve", "SUCCEEDED"), ("cancel_mission", "CANCELLED")):
            response = client.post("/api/missions", json={"instruction": "保持姿态"})
            mission_id = response.json()["mission_id"]
            deadline = monotonic() + 2
            while monotonic() < deadline:
                requests = client.get("/api/state").json()["pending_hitl"]
                if requests:
                    break
                sleep(0.01)
            else:
                pytest.fail("未收到人工审批请求")
            request = requests[0]
            assert request["mission_id"] == mission_id
            result = client.post(
                f"/api/hitl/{request['request_id']}/resolve",
                json={
                    "decision": decision,
                    "operator_id": "测试员",
                },
            )
            assert result.status_code == 200
            assert app.missions.wait(mission_id, 3).status == expected
