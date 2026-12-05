from __future__ import annotations

import base64
import io
import json
import threading
from typing import Any

import httpx
import pytest
from PIL import Image

from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.schemas import ObservationPayload


def _start(adapter: FakeManipulationAdapter) -> ObservationPayload:
    return adapter.start_episode(task_id="fake_pick_place", seed=0, episode_id="demo")


def test_sensor_bus_retains_latest_online_observation() -> None:
    from bigsmall_harness.perception import SensorBus

    adapter = FakeManipulationAdapter()
    bus = SensorBus()
    assert bus.latest() is None
    bus.publish(_start(adapter))
    second = adapter.hold(0.2).observation
    assert second is not None
    bus.publish(second)
    assert bus.latest() == second


def test_proprio_pipeline_preserves_effects_and_measured_motion() -> None:
    from bigsmall_harness.perception import PerceptionPipeline

    adapter = FakeManipulationAdapter(target_drift_m_s=0.04)
    pipeline = PerceptionPipeline(default_geometric_error_m=0.008, default_motion_bound_m_s=0.01)
    observation = _start(adapter)
    initial = pipeline.process(observation)
    assert initial.observation_id == observation.observation_id
    assert initial.timestamp_s == 0.0
    assert initial.proprio["tcp_pose"] == (0.35, 0.0, 0.35, 0.0, 0.0, 0.0)
    assert initial.predicates["scene_ready"]
    assert initial.predicates["gripper_open"]
    assert not initial.predicates["holding_object"]
    assert initial.entities["target"].source_camera == "overhead_rgbd"
    assert initial.entities["target"].position_m is None
    assert initial.motion_bound_m_s == 0.01
    later = adapter.hold(0.5).observation
    assert later is not None
    state = pipeline.process(later)
    assert state.timestamp_s == 0.5
    assert state.proprio["estimated_target_xy"] == (0.38, 0.02)
    assert state.geometric_error_bound_m == 0.008
    assert state.entities["target"].velocity_m_s == pytest.approx((0.0, 0.04, 0.0))
    assert state.motion_bound_m_s == pytest.approx(0.04)
    assert pipeline.process(later).motion_bound_m_s == pytest.approx(0.04)


def test_invalid_vision_carries_no_target_estimate() -> None:
    from bigsmall_harness.perception import PerceptionPipeline

    observation = _start(FakeManipulationAdapter()).model_copy(update={"sensor_status": "INVALID"})
    state = PerceptionPipeline().process(observation)
    assert "target" not in state.entities
    assert "estimated_target_xy" not in state.proprio
    assert not state.predicates["target_visible"]


def test_opt_in_fake_camera_png_tracks_online_scene() -> None:
    assert _start(FakeManipulationAdapter()).cameras == ()
    adapter = FakeManipulationAdapter(render_camera=True, target_drift_m_s=0.1)
    first = _start(adapter)
    second = adapter.hold(0.5).observation
    assert second is not None
    (first_frame,) = first.cameras
    (second_frame,) = second.cameras
    assert first_frame.camera_id == "overhead_rgbd"
    assert first_frame.calibration_version == first.calibration_version
    png = first_frame.rgb_png_base64
    assert png is not None
    assert second_frame.rgb_png_base64 != png
    with Image.open(io.BytesIO(base64.b64decode(png))) as image:
        assert image.format == "PNG"
        assert image.size == (first_frame.width, first_frame.height)


def test_edge_scene_keeps_proprio_available_while_model_is_offline() -> None:
    from bigsmall_harness.models import ModelGateway, ModelProfile
    from bigsmall_harness.perception import EdgeVLMSceneNode, PerceptionPipeline, ProprioStateNode

    contacted = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def offline(request: httpx.Request) -> httpx.Response:
        contacted.set()
        release.wait(2.0)
        finished.set()
        raise httpx.ConnectError("offline", request=request)

    gateway = ModelGateway(
        [ModelProfile(tier="edge", provider="ollama", base_url="http://localhost", model="vlm")],
        transport=httpx.MockTransport(offline),
    )
    with EdgeVLMSceneNode(gateway) as node:
        pipeline = PerceptionPipeline(nodes=[ProprioStateNode(), node])
        observation = _start(FakeManipulationAdapter(render_camera=True))
        try:
            state = pipeline.process(observation)
            assert contacted.wait(1.0)
            assert not finished.is_set()
            assert state.predicates["scene_ready"]
        finally:
            release.set()
    assert pipeline.process(observation).predicates["scene_ready"]


def test_edge_scene_contributes_current_frame_predicates_without_overriding_proprio() -> None:
    from bigsmall_harness.models import ModelGateway, ModelProfile
    from bigsmall_harness.perception import EdgeVLMSceneNode, PerceptionPipeline, ProprioStateNode

    def complete(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        assert payload["messages"][0]["images"]
        scene = {
            "entities": [
                {"entity_id": "cup", "label": "cup", "bbox_2d": [15, 20, 45, 55], "confidence": 0.8}
            ],
            "predicates": {"cup_visible": True, "gripper_open": False},
        }
        return httpx.Response(
            200, json={"message": {"content": json.dumps(scene)}, "eval_count": 30}
        )

    gateway = ModelGateway(
        [ModelProfile(tier="edge", provider="ollama", base_url="http://localhost", model="vlm")],
        transport=httpx.MockTransport(complete),
    )
    observation = _start(FakeManipulationAdapter(render_camera=True))
    with EdgeVLMSceneNode(gateway) as node:
        pipeline = PerceptionPipeline(nodes=[ProprioStateNode(), node])
        pipeline.process(observation)
    current = pipeline.process(observation)
    assert current.entities["cup"].bbox_2d == (15, 20, 45, 55)
    assert current.predicates["cup_visible"]
    assert current.predicates["gripper_open"]
    assert (
        "cup"
        not in pipeline.process(
            observation.model_copy(update={"observation_id": "fresh-obs"})
        ).entities
    )


def test_gateway_degrades_once_after_consecutive_timeouts() -> None:
    from bigsmall_harness.models import ModelGateway, ModelProfile

    requests: list[tuple[str, str]] = []
    events: list[tuple[str, dict[str, Any]]] = []

    def complete(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.host, request.url.path))
        if request.url.host == "cloud.example":
            raise httpx.ReadTimeout("cloud timeout", request=request)
        return httpx.Response(200, json={"message": {"content": "edge response"}, "eval_count": 7})

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud", provider="openai", base_url="https://cloud.example/v1", model="cloud"
            ),
            ModelProfile(
                tier="edge", provider="ollama", base_url="http://localhost", model="local"
            ),
        ],
        emit=lambda name, payload: events.append((name, payload)),
        transport=httpx.MockTransport(complete),
        consecutive_timeout_threshold=2,
    )
    messages = [{"role": "user", "content": "Describe the scene"}]
    first = gateway.complete(messages)
    assert (first.text, first.tier, first.tokens, first.model) == (
        "edge response",
        "edge",
        7,
        "local",
    )
    assert first.latency_ms >= 0
    assert events == []
    gateway.complete(messages)
    gateway.complete(messages)
    assert requests.count(("cloud.example", "/v1/chat/completions")) == 2
    assert requests.count(("localhost", "/api/chat")) == 3
    assert [name for name, _ in events] == ["model_degraded"]
    assert gateway.status()["current_tier"] == "edge"


def test_gateway_stops_using_cloud_after_response_exceeds_latency_budget() -> None:
    from bigsmall_harness.models import ModelGateway, ModelProfile

    times = iter((0.0, 0.2, 0.2, 0.201))
    providers: list[str] = []

    def complete(request: httpx.Request) -> httpx.Response:
        providers.append(request.url.host)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": request.url.host}}],
                "usage": {"total_tokens": 3},
            },
        )

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud",
                provider="openai",
                base_url="https://cloud.example",
                model="cloud",
                max_latency_ms=100,
            ),
            ModelProfile(tier="edge", provider="vllm", base_url="http://localhost", model="local"),
        ],
        transport=httpx.MockTransport(complete),
        monotonic=lambda: next(times),
    )
    assert gateway.complete([{"role": "user", "content": "Hello"}]).text == "localhost"
    assert providers == ["cloud.example", "localhost"]


def test_gateway_falls_back_when_cloud_returns_no_choices() -> None:
    from bigsmall_harness.models import ModelGateway, ModelProfile

    def complete(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cloud.example":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ready"}}]})

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud", provider="openai", base_url="https://cloud.example", model="cloud"
            ),
            ModelProfile(tier="edge", provider="vllm", base_url="http://localhost", model="local"),
        ],
        transport=httpx.MockTransport(complete),
    )
    assert gateway.complete([{"role": "user", "content": "Hello"}]).text == "ready"
