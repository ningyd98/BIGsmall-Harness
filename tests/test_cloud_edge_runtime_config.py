from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.models.gateway import ModelGateway, ModelProfile
from bigsmall_harness.perception.pipeline import ProprioStateNode
from bigsmall_harness.studio.server import create_studio_app

_APP = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"


def test_model_gateway_runtime_cloud_config_never_leaks_api_key() -> None:
    seen_auth: list[str] = []
    emitted: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            seen_auth.append(request.headers.get("Authorization", ""))
            return httpx.Response(200, json={"data": [{"id": "gpt-test-cloud"}]})
        if request.url.path.endswith("/chat/completions"):
            seen_auth.append(request.headers.get("Authorization", ""))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "cloud-ok"}}],
                    "usage": {"total_tokens": 42},
                },
            )
        if request.url.path.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "edge-8b"}]})
        return httpx.Response(
            200,
            json={"message": {"content": "edge-ok"}, "prompt_eval_count": 5, "eval_count": 5},
        )

    edge = ModelProfile(
        tier="edge",
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        model="edge-8b",
    )
    gw = ModelGateway(
        (edge,),
        emit=lambda kind, payload: emitted.append((kind, payload)),
        transport=httpx.MockTransport(handler),
    )
    assert gw.status()["current_tier"] == "edge"

    secret = "sk-live-super-secret-value-1234567890"
    cloud = ModelProfile(
        tier="cloud",
        provider="openai_compatible",
        base_url="https://cloud.example.com/v1",
        model="gpt-test-cloud",
        api_key_env="UNSET_CLOUD_KEY_FOR_TEST",
        supports_vision=True,
    )
    health = gw.configure_cloud(cloud, api_key=secret)
    serialized = json.dumps(health, ensure_ascii=False) + json.dumps(emitted, ensure_ascii=False)
    assert secret not in serialized
    assert health["current_tier"] == "cloud"
    assert health["profiles"][0]["api_key_configured"] is True
    assert health["profiles"][0]["available"] is True

    resp = gw.complete([{"role": "user", "content": "hi"}])
    assert resp.tier == "cloud"
    assert resp.text == "cloud-ok"
    assert f"Bearer {secret}" in seen_auth

    cleared = gw.clear_cloud()
    assert cleared["current_tier"] == "edge"
    assert all(p["tier"] != "cloud" for p in cleared["profiles"])
    resp_edge = gw.complete([{"role": "user", "content": "hi"}])
    assert resp_edge.tier == "edge"
    assert resp_edge.text == "edge-ok"


def test_studio_cloud_model_api_and_secret_redaction(tmp_path: Path) -> None:
    spec = AppSpec.from_yaml(_APP).model_copy(update={"session_root": tmp_path / "sessions"})
    embodied = EmbodiedApp(spec)
    secret = "sk-studio-secret-token-9876543210"
    with TestClient(create_studio_app(embodied)) as client:
        resp = client.post(
            "/api/models/cloud",
            json={
                "base_url": "https://127.0.0.1:1/v1",
                "model": "gpt-cloud-demo",
                "api_key": secret,
                "supports_vision": True,
                "timeout_s": 0.2,
                "max_latency_ms": 200.0,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert secret not in json.dumps(body, ensure_ascii=False)
        assert body["profiles"][0]["tier"] == "cloud"
        assert body["profiles"][0]["api_key_configured"] is True

        reset_resp = client.post("/api/models/cloud/reset-circuit")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["cloud_degraded"] is False

        clear_resp = client.post("/api/models/cloud/clear")
        assert clear_resp.status_code == 200
        assert all(p["tier"] != "cloud" for p in clear_resp.json()["profiles"])

    events_text = (embodied.events.session_dir / "events.jsonl").read_text(encoding="utf-8")
    assert secret not in events_text


def test_all_table_anchors_respect_franka_circular_reach_radius() -> None:
    anchors = ProprioStateNode._build_table_anchors(
        (0.489, 0.0, 0.0),
        (-0.01, 0.99, -0.44, 0.44),
        (0.20, 0.25, 0.004),
    )
    assert len(anchors) == 10
    for name, coords in anchors.items():
        r = math.hypot(coords[0], coords[1])
        assert r <= 0.525, f"{name} radius {r:.3f}m exceeds Franka vertical-descent envelope"
