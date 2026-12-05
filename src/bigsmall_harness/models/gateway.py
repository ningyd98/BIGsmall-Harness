"""Shared chat completion interface for cloud and edge models."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

ModelTier = Literal["cloud", "edge"]
_HEALTH_TIMEOUT_S = 1.0


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: ModelTier
    provider: Literal["openai", "openai_compatible", "ollama", "vllm", "offline"]
    base_url: str = ""
    model: str = Field(min_length=1)
    base_url_env: str | None = None
    model_env: str | None = None
    api_key_env: str | None = None
    timeout_s: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)
    max_latency_ms: float = Field(default=5000.0, gt=0.0, allow_inf_nan=False)
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    disable_thinking: bool = False
    json_mode: bool = False
    supports_vision: bool = False

    @model_validator(mode="before")
    @classmethod
    def apply_environment(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        for field in ("model", "base_url"):
            name = data.get(f"{field}_env")
            if isinstance(name, str) and name:
                override = os.getenv(name, "").strip()
                if override:
                    data[field] = override
        return data

    @model_validator(mode="after")
    def validate_endpoint(self) -> ModelProfile:
        if self.provider != "offline":
            url = HttpUrl(self.base_url)
            if url.username or url.password or url.query or url.fragment:
                raise ValueError("base_url must be an HTTP endpoint without credentials or query")
        elif self.tier != "edge":
            raise ValueError("offline profiles must belong to the edge tier")
        return self


@dataclass(frozen=True)
class ModelResponse:
    text: str
    tier: ModelTier
    latency_ms: float
    tokens: int
    model: str


class ModelUnavailableError(RuntimeError):
    """No configured profile can complete this request."""


class _LatencyBudgetExceeded(ModelUnavailableError):
    pass


def _chat_endpoint(profile: ModelProfile) -> str:
    base = profile.base_url.rstrip("/")
    if profile.provider == "ollama":
        if base.endswith("/api/chat"):
            return base
        return f"{base.removesuffix('/api')}/api/chat"
    if base.endswith("/chat/completions"):
        return base
    path = httpx.URL(base).path.strip("/")
    suffix = "/chat/completions" if path else "/v1/chat/completions"
    return f"{base}{suffix}"


def _models_endpoint(profile: ModelProfile) -> str:
    chat_endpoint = _chat_endpoint(profile)
    if profile.provider == "ollama":
        return f"{chat_endpoint.removesuffix('/chat')}/tags"
    return f"{chat_endpoint.removesuffix('/chat/completions')}/models"


def _auth_headers(profile: ModelProfile) -> dict[str, str]:
    if not profile.api_key_env:
        return {}
    token = os.getenv(profile.api_key_env, "").strip()
    if not token:
        raise ModelUnavailableError("模型 API 密钥环境变量未设置")
    return {"Authorization": f"Bearer {token}"}


def _normalized_ollama_model_name(name: str) -> str:
    name = name.lower().removeprefix("https://").removeprefix("http://")
    name = name.removeprefix("registry.ollama.ai/")
    if name.count("/") == 1:
        name = name.removeprefix("library/")
    if ":" not in name.rsplit("/", 1)[-1]:
        return f"{name}:latest"
    return name


def _model_is_listed(profile: ModelProfile, body: Any) -> bool:
    ollama = profile.provider == "ollama"
    entries = body.get("models" if ollama else "data") if isinstance(body, dict) else None
    if not isinstance(entries, list):
        raise ValueError("模型目录响应格式无效")
    if not ollama:
        return any(
            isinstance(entry, dict) and entry.get("id") == profile.model for entry in entries
        )
    expected = _normalized_ollama_model_name(profile.model)
    return any(
        _normalized_ollama_model_name(name) == expected
        for entry in entries
        if isinstance(entry, dict)
        for name in (entry.get("name"), entry.get("model"))
        if isinstance(name, str)
    )


def _append_camera_content(
    messages: list[dict[str, Any]], camera_content: dict[str, Any]
) -> list[dict[str, Any]]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            parts = content
        elif content is None:
            parts = []
        else:
            raise ValueError("用户消息内容必须是文本或内容列表")
        result = messages.copy()
        result[index] = {**message, "content": [*parts, camera_content]}
        return result
    return messages


def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            normalized.append(message)
            continue
        texts = []
        images = []
        for part in content:
            if part["type"] == "text":
                texts.append(part["text"])
            elif part["type"] == "image_url":
                url = part["image_url"]["url"]
                if not url.startswith("data:image/") or ";base64," not in url:
                    raise ValueError("Ollama images must be supplied as base64 data URLs")
                images.append(url.split(";base64,", 1)[1])
            else:
                raise ValueError("unsupported Ollama message content")
        result = {**message, "content": "\n".join(texts)}
        if images:
            result["images"] = [*(message.get("images") or []), *images]
        normalized.append(result)
    return normalized


class ModelGateway:
    """Route requests through ordered cloud and edge profiles and trip the cloud circuit."""

    def __init__(
        self,
        profiles: Sequence[ModelProfile],
        *,
        emit: Callable[[str, dict[str, Any]], None] | None = None,
        consecutive_timeout_threshold: int = 2,
        transport: httpx.BaseTransport | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if consecutive_timeout_threshold < 1:
            raise ValueError("consecutive_timeout_threshold must be positive")
        self._profiles = tuple(profiles)
        self._cloud = tuple(profile for profile in profiles if profile.tier == "cloud")
        self._edge = tuple(
            profile
            for profile in profiles
            if profile.tier == "edge" and profile.provider != "offline"
        )
        self._emit = emit
        self._threshold = consecutive_timeout_threshold
        self._transport = transport
        self._monotonic = monotonic
        self._lock = Lock()
        self._cloud_degraded = False
        self._consecutive_timeouts = 0
        self._last_latency_ms: dict[ModelProfile, float] = {}
        self._current_tier: ModelTier | Literal["offline"] = (
            "cloud" if self._cloud else "edge" if self._edge else "offline"
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_snapshot()

    def check_health(self) -> dict[str, Any]:
        """查询模型目录，返回可用性、路由状态以及探测和补全请求的耗时。"""
        probes = [self._probe(profile) for profile in self._profiles]
        with self._lock:
            status = self._status_snapshot()
            for profile, result, probe in zip(
                self._profiles, status["profiles"], probes, strict=True
            ):
                result.update(probe, last_latency_ms=self._last_latency_ms.get(profile))
        return status

    def _status_snapshot(self) -> dict[str, Any]:
        return {
            "profiles": [profile.model_dump(mode="json") for profile in self._profiles],
            "current_tier": self._current_tier,
            "cloud_degraded": self._cloud_degraded,
            "consecutive_timeouts": self._consecutive_timeouts,
        }

    def _probe(self, profile: ModelProfile) -> dict[str, Any]:
        if profile.provider == "offline":
            return {"available": False, "probe_latency_ms": None, "error": "离线配置没有模型端点"}
        try:
            headers = _auth_headers(profile)
        except ModelUnavailableError as exc:
            return {"available": False, "probe_latency_ms": None, "error": str(exc)}

        timeout = min(_HEALTH_TIMEOUT_S, profile.timeout_s, profile.max_latency_ms / 1000.0)
        start = self._monotonic()
        error = None
        try:
            with self._client(profile, timeout=timeout) as client:
                response = client.get(_models_endpoint(profile), headers=headers)
                response.raise_for_status()
            if not _model_is_listed(profile, response.json()):
                error = "端点未列出配置的模型"
        except httpx.TimeoutException:
            error = "模型健康探测超时"
        except httpx.HTTPStatusError as exc:
            error = f"模型健康探测返回 HTTP {exc.response.status_code}"
        except (httpx.HTTPError, httpx.InvalidURL):
            error = "无法连接模型端点"
        except ValueError:
            error = "模型目录响应格式无效"
        return {
            "available": error is None,
            "probe_latency_ms": (self._monotonic() - start) * 1000.0,
            "error": error,
        }

    def _client(self, profile: ModelProfile, *, timeout: float) -> httpx.Client:
        return httpx.Client(
            timeout=timeout,
            transport=self._transport,
            trust_env=profile.tier == "cloud",
        )

    def complete(
        self, messages: list[dict[str, Any]], *, camera_content: dict[str, Any] | None = None
    ) -> ModelResponse:
        with self._lock:
            cloud = () if self._cloud_degraded else self._cloud
        failures: list[Exception] = []
        for profile in cloud:
            try:
                response = self._request(profile, messages, camera_content=camera_content)
            except _LatencyBudgetExceeded as exc:
                failures.append(exc)
                self._degrade(profile, "latency_budget_exceeded")
                break
            except httpx.TimeoutException as exc:
                failures.append(exc)
                if self._record_timeout(profile):
                    break
            except (ModelUnavailableError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                failures.append(exc)
                with self._lock:
                    self._consecutive_timeouts = 0
            else:
                with self._lock:
                    self._consecutive_timeouts = 0
                    if not self._cloud_degraded:
                        self._current_tier = "cloud"
                return response
        try:
            response = self.complete_edge(messages, camera_content=camera_content)
        except ModelUnavailableError as exc:
            with self._lock:
                self._current_tier = "offline"
            raise ModelUnavailableError("no model completion available") from (
                exc if self._edge else next(iter(reversed(failures)), None)
            )
        with self._lock:
            self._current_tier = "edge"
        return response

    def complete_edge(
        self,
        messages: list[dict[str, Any]],
        *,
        camera_content: dict[str, Any] | None = None,
        update_tier: bool = False,
    ) -> ModelResponse:
        """仅使用边端模型，并按需记录本次请求的路由层级。"""
        last_error: Exception | None = None
        for profile in self._edge:
            try:
                response = self._request(profile, messages, camera_content=camera_content)
            except (ModelUnavailableError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                last_error = exc
            else:
                if update_tier:
                    with self._lock:
                        self._current_tier = "edge"
                return response
        if update_tier:
            with self._lock:
                self._current_tier = "offline"
        raise ModelUnavailableError("no edge model completion available") from last_error

    def _record_timeout(self, profile: ModelProfile) -> bool:
        with self._lock:
            self._consecutive_timeouts += 1
            reached_threshold = self._consecutive_timeouts >= self._threshold
        if reached_threshold:
            self._degrade(profile, "consecutive_timeouts")
        return reached_threshold

    def _degrade(self, profile: ModelProfile, reason: str) -> None:
        with self._lock:
            if self._cloud_degraded:
                return
            self._cloud_degraded = True
            self._current_tier = "edge" if self._edge else "offline"
        if self._emit is not None:
            self._emit(
                "model_degraded",
                {
                    "from_tier": "cloud",
                    "to_tier": self.status()["current_tier"],
                    "reason": reason,
                    "model": profile.model,
                },
            )

    def _request(
        self,
        profile: ModelProfile,
        messages: list[dict[str, Any]],
        *,
        camera_content: dict[str, Any] | None,
    ) -> ModelResponse:
        headers = _auth_headers(profile)
        if camera_content is not None and profile.supports_vision:
            messages = _append_camera_content(messages, camera_content)
        payload = {
            "model": profile.model,
            "messages": _ollama_messages(messages) if profile.provider == "ollama" else messages,
            "stream": False,
        }
        if profile.provider == "ollama":
            if profile.disable_thinking:
                payload["think"] = False
            if profile.json_mode:
                payload["format"] = "json"
        elif profile.reasoning_effort is not None:
            payload["reasoning_effort"] = profile.reasoning_effort
        start = self._monotonic()
        budget_s = profile.max_latency_ms / 1000.0
        try:
            try:
                with self._client(profile, timeout=min(profile.timeout_s, budget_s)) as client:
                    response = client.post(_chat_endpoint(profile), headers=headers, json=payload)
                    response.raise_for_status()
            finally:
                elapsed_s = self._monotonic() - start
                latency_ms = elapsed_s * 1000.0
                with self._lock:
                    self._last_latency_ms[profile] = latency_ms
        except httpx.TimeoutException as exc:
            if budget_s <= profile.timeout_s and elapsed_s >= budget_s:
                raise _LatencyBudgetExceeded("model response exceeded its latency budget") from exc
            raise
        if latency_ms >= profile.max_latency_ms:
            raise _LatencyBudgetExceeded("model response exceeded its latency budget")
        try:
            body = response.json()
            if profile.provider == "ollama":
                text = body["message"]["content"]
                tokens = (body.get("prompt_eval_count") or 0) + (body.get("eval_count") or 0)
            else:
                text = body["choices"][0]["message"]["content"]
                tokens = (body.get("usage") or {}).get("total_tokens") or 0
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise ModelUnavailableError("invalid model response") from exc
        if not isinstance(text, str) or not text.strip():
            raise ModelUnavailableError("model response has no completion text")
        return ModelResponse(
            text=text,
            tier=profile.tier,
            latency_ms=latency_ms,
            tokens=tokens if type(tokens) is int and tokens >= 0 else 0,
            model=profile.model,
        )
