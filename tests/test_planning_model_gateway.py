import json
from copy import deepcopy
from typing import Any, Literal

import httpx
import pytest

from bigsmall_harness.models import ModelGateway, ModelProfile, ModelUnavailableError


@pytest.mark.parametrize(
    ("settings", "native_options"),
    [
        ({}, {}),
        (
            {"disable_thinking": True, "json_mode": True, "reasoning_effort": "high"},
            {"think": False, "format": "json"},
        ),
    ],
)
def test_ollama_chat_uses_native_options(
    settings: dict[str, Any], native_options: dict[str, Any]
) -> None:
    messages = [{"role": "user", "content": "扫描桌面"}]

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        assert "Authorization" not in request.headers
        assert json.loads(request.content) == {
            "model": "local:4b",
            "messages": messages,
            "stream": False,
            **native_options,
        }
        return httpx.Response(
            200,
            json={
                "model": "local:4b",
                "message": {"role": "assistant", "content": "{}"},
                "done": True,
                "prompt_eval_count": 6,
                "eval_count": 4,
            },
        )

    profile = ModelProfile(
        tier="edge",
        provider="ollama",
        base_url="http://localhost/api/",
        model="local:4b",
        **settings,
    )
    gateway = ModelGateway([profile], transport=httpx.MockTransport(respond))

    response = gateway.complete(messages)

    assert (response.model, response.text, response.tokens) == ("local:4b", "{}", 10)


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "vllm"])
def test_compatible_chat_passes_reasoning_effort(
    provider: Literal["openai", "openai_compatible", "vllm"],
) -> None:
    messages = [{"role": "user", "content": "扫描桌面"}]

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/llm/v1/chat/completions"
        assert json.loads(request.content) == {
            "model": "cloud-model",
            "messages": messages,
            "stream": False,
            "reasoning_effort": "none",
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "{}"}}],
                "usage": {"total_tokens": 9},
            },
        )

    profile = ModelProfile(
        tier="cloud",
        provider=provider,
        base_url="https://cloud.example/llm/v1/chat/completions",
        model="cloud-model",
        reasoning_effort="none",
        disable_thinking=True,
        json_mode=True,
    )
    gateway = ModelGateway([profile], transport=httpx.MockTransport(respond))

    assert gateway.complete(messages).tokens == 9


@pytest.mark.parametrize("cloud_vision", [False, True])
def test_camera_content_follows_profile_during_fallback(cloud_vision: bool) -> None:
    messages = [
        {"role": "user", "content": "上一条消息"},
        {"role": "user", "content": "扫描桌面"},
        {"role": "assistant", "content": "收到"},
    ]
    original = deepcopy(messages)
    image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Y2FtZXJh"}}
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if request.url.host == "cloud.example":
            raise httpx.ReadTimeout("cloud timeout", request=request)
        return httpx.Response(200, json={"message": {"content": "{}"}, "done": True})

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud",
                provider="openai",
                base_url="https://cloud.example",
                model="cloud",
                supports_vision=cloud_vision,
            ),
            ModelProfile(
                tier="edge",
                provider="ollama",
                base_url="http://localhost",
                model="edge",
                supports_vision=not cloud_vision,
            ),
        ],
        consecutive_timeout_threshold=1,
        transport=httpx.MockTransport(respond),
    )

    assert gateway.complete(messages, camera_content=image).tier == "edge"
    assert gateway.complete(messages, camera_content=image).tier == "edge"

    cloud_message = {**original[1]}
    edge_message = {**original[1]}
    if cloud_vision:
        cloud_message["content"] = [{"type": "text", "text": "扫描桌面"}, image]
    else:
        edge_message["images"] = ["Y2FtZXJh"]
    assert [payload["model"] for payload in requests] == ["cloud", "edge", "edge"]
    assert requests[0]["messages"] == [original[0], cloud_message, original[2]]
    assert (
        requests[1]["messages"]
        == requests[2]["messages"]
        == [original[0], edge_message, original[2]]
    )
    assert messages == original


@pytest.mark.parametrize("supports_vision", [False, True])
def test_complete_edge_preserves_caller_supplied_images(supports_vision: bool) -> None:
    parts = [
        {"type": "text", "text": "扫描桌面"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,ZXhpc3Rpbmc="}},
    ]
    messages = [{"role": "user", "content": parts, "images": ["bmF0aXZl"]}]
    original = deepcopy(messages)
    camera = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Y2FtZXJh"}}

    def respond(request: httpx.Request) -> httpx.Response:
        expected_images = ["bmF0aXZl", "ZXhpc3Rpbmc="]
        if supports_vision:
            expected_images.append("Y2FtZXJh")
        assert json.loads(request.content)["messages"] == [
            {"role": "user", "content": "扫描桌面", "images": expected_images}
        ]
        return httpx.Response(200, json={"message": {"content": "{}"}, "done": True})

    profile = ModelProfile(
        tier="edge",
        provider="ollama",
        base_url="http://localhost",
        model="edge",
        supports_vision=supports_vision,
    )
    gateway = ModelGateway([profile], transport=httpx.MockTransport(respond))

    assert gateway.complete_edge(messages, camera_content=camera).tier == "edge"
    assert messages == original


@pytest.mark.parametrize(
    ("available", "update_tier", "expected_tier"),
    [
        (True, True, "edge"),
        (False, True, "offline"),
        (True, False, "cloud"),
        (False, False, "cloud"),
    ],
)
def test_complete_edge_updates_current_tier_only_when_requested(
    available: bool, update_tier: bool, expected_tier: str
) -> None:
    attempted: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempted.append(request.url.host)
        if available and request.url.host == "edge2.example":
            return httpx.Response(200, json={"message": {"content": "{}"}})
        return httpx.Response(503)

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud", provider="openai", model="cloud", base_url="https://cloud.example"
            ),
            ModelProfile(
                tier="edge", provider="ollama", model="edge1", base_url="http://edge1.example"
            ),
            ModelProfile(
                tier="edge", provider="ollama", model="edge2", base_url="http://edge2.example"
            ),
        ],
        transport=httpx.MockTransport(respond),
    )
    messages = [{"role": "user", "content": "扫描桌面"}]
    options = {"update_tier": True} if update_tier else {}

    if available:
        assert gateway.complete_edge(messages, **options).model == "edge2"
    else:
        with pytest.raises(ModelUnavailableError):
            gateway.complete_edge(messages, **options)

    assert attempted == ["edge1.example", "edge2.example"]
    assert gateway.status()["current_tier"] == expected_tier
    assert gateway.status()["cloud_degraded"] is False


def test_health_checks_configured_models_without_changing_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLANNING_TEST_API_KEY", "  fake-token  ")
    clock = 0.0
    probes: list[str] = []
    events: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cloud.example":
            assert request.headers["Authorization"] == "Bearer fake-token"
            if request.method == "POST":
                clock_step(0.125)
                raise httpx.ReadTimeout("timeout", request=request)
            assert request.url.path == "/llm/v1/models"
            response = {"object": "list", "data": [{"id": "cloud-model", "object": "model"}]}
        else:
            assert "Authorization" not in request.headers
            if request.method == "POST":
                clock_step(0.25)
                return httpx.Response(200, json={"message": {"content": "{}"}, "done": True})
            assert request.url.path == "/api/tags"
            response = {"models": [{"name": "lab/edge-model:latest", "model": "lab/edge-model"}]}
        assert request.method == "GET"
        assert max(request.extensions["timeout"].values()) <= 1.0
        probes.append(request.url.host)
        clock_step(0.0625)
        return httpx.Response(200, json=response)

    def clock_step(seconds: float) -> None:
        nonlocal clock
        clock += seconds

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud",
                provider="openai_compatible",
                model="cloud-model",
                base_url="https://cloud.example/llm/v1/chat/completions",
                api_key_env="PLANNING_TEST_API_KEY",
            ),
            ModelProfile(
                tier="edge",
                provider="ollama",
                model="https://registry.ollama.ai/lab/edge-model",
                base_url="http://localhost/api/chat",
            ),
            ModelProfile(
                tier="edge",
                provider="ollama",
                model="lab/edge-model:8b",
                base_url="http://localhost",
            ),
        ],
        consecutive_timeout_threshold=1,
        emit=lambda kind, _: events.append(kind),
        transport=httpx.MockTransport(respond),
        monotonic=lambda: clock,
    )
    assert gateway.complete([{"role": "user", "content": "扫描桌面"}]).tier == "edge"
    previous_status = gateway.status()

    health = gateway.check_health()

    assert probes == ["cloud.example", "localhost", "localhost"]
    assert health["cloud_degraded"] is True
    assert health["consecutive_timeouts"] == 1
    assert health["current_tier"] == "edge"
    assert gateway.status() == previous_status
    assert events == ["model_degraded"]
    assert [item["available"] for item in health["profiles"]] == [True, True, False]
    assert [item["last_latency_ms"] for item in health["profiles"]] == [125.0, 250.0, None]
    assert [item["probe_latency_ms"] for item in health["profiles"]] == [62.5] * 3
    assert "模型" in health["profiles"][2]["error"]
    assert "fake-token" not in json.dumps(health)


def test_health_skips_offline_and_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLANNING_TEST_API_KEY", "  ")

    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Unexpected HTTP request to {request.url}")

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud",
                provider="openai",
                model="cloud-model",
                base_url="https://cloud.example",
                api_key_env="PLANNING_TEST_API_KEY",
            ),
            ModelProfile(tier="edge", provider="offline", model="offline"),
        ],
        transport=httpx.MockTransport(respond),
    )

    health = gateway.check_health()

    assert health["current_tier"] == "cloud"
    assert [item["available"] for item in health["profiles"]] == [False, False]
    assert [item["probe_latency_ms"] for item in health["profiles"]] == [None, None]
    assert "密钥" in health["profiles"][0]["error"]
    assert "离线" in health["profiles"][1]["error"]


@pytest.mark.parametrize("failure", ["timeout", "status", "invalid_catalog"])
def test_probe_errors_leave_cloud_routing_unchanged(failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        if failure == "timeout":
            raise httpx.ReadTimeout("private upstream detail", request=request)
        if failure == "status":
            return httpx.Response(401, text="private upstream detail")
        return httpx.Response(200, json={"data": "private upstream detail"})

    gateway = ModelGateway(
        [
            ModelProfile(
                tier="cloud", provider="openai", base_url="https://cloud.example", model="c"
            )
        ],
        consecutive_timeout_threshold=1,
        transport=httpx.MockTransport(respond),
    )

    health = gateway.check_health()

    assert health["current_tier"] == "cloud"
    assert health["cloud_degraded"] is False
    assert health["consecutive_timeouts"] == 0
    assert health["profiles"][0]["available"] is False
    assert health["profiles"][0]["probe_latency_ms"] >= 0
    assert health["profiles"][0]["last_latency_ms"] is None
    assert "private upstream detail" not in health["profiles"][0]["error"]


@pytest.mark.parametrize("provider", ["ollama", "openai_compatible"])
@pytest.mark.parametrize("options", [None, {"enable_thinking": False}])
def test_edge_template_options_are_opt_in(provider, options):
    model = "Qwen3.5-9B-MLX-4bit"
    schema = {"type": "json_schema", "json_schema": {"name": "action", "strict": True}}

    def reply(request):
        body = json.loads(request.content)
        assert body["model"] == model
        if provider == "openai_compatible":
            assert body["response_format"] == schema
            if options is not None:
                assert body["chat_template_kwargs"] == {"enable_thinking": False}
            else:
                assert "chat_template_kwargs" not in body
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        assert "chat_template_kwargs" not in body
        return httpx.Response(200, json={"message": {"content": "{}"}})

    profile = ModelProfile(
        tier="edge", provider=provider, base_url="http://127.0.0.1:18234/v1", model=model
    )
    gateway = ModelGateway([profile], transport=httpx.MockTransport(reply))
    assert (
        gateway.complete_edge(
            [{"role": "user", "content": "test"}],
            chat_template_kwargs=options,
            response_format=schema,
        ).text
        == "{}"
    )
