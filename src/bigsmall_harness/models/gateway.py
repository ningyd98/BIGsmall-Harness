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
            result["images"] = images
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
        self._current_tier: ModelTier | Literal["offline"] = (
            "cloud" if self._cloud else "edge" if self._edge else "offline"
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "profiles": [profile.model_dump(mode="json") for profile in self._profiles],
                "current_tier": self._current_tier,
                "cloud_degraded": self._cloud_degraded,
                "consecutive_timeouts": self._consecutive_timeouts,
            }

    def complete(self, messages: list[dict[str, Any]]) -> ModelResponse:
        with self._lock:
            cloud = () if self._cloud_degraded else self._cloud
        failures: list[Exception] = []
        for profile in cloud:
            try:
                response = self._request(profile, messages)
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
            response = self.complete_edge(messages)
        except ModelUnavailableError as exc:
            with self._lock:
                self._current_tier = "offline"
            raise ModelUnavailableError("no model completion available") from (
                exc if self._edge else next(iter(reversed(failures)), None)
            )
        with self._lock:
            self._current_tier = "edge"
        return response

    def complete_edge(self, messages: list[dict[str, Any]]) -> ModelResponse:
        """Complete a camera request using only configured edge endpoints."""
        last_error: Exception | None = None
        for profile in self._edge:
            try:
                return self._request(profile, messages)
            except (ModelUnavailableError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                last_error = exc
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

    def _request(self, profile: ModelProfile, messages: list[dict[str, Any]]) -> ModelResponse:
        headers: dict[str, str] = {}
        if profile.api_key_env:
            token = os.getenv(profile.api_key_env)
            if not token:
                raise ModelUnavailableError("model API key environment variable is unset")
            headers["Authorization"] = f"Bearer {token}"
        payload = {
            "model": profile.model,
            "messages": _ollama_messages(messages) if profile.provider == "ollama" else messages,
            "stream": False,
        }
        start = self._monotonic()
        budget_s = profile.max_latency_ms / 1000.0
        try:
            with httpx.Client(
                timeout=min(profile.timeout_s, budget_s),
                transport=self._transport,
                trust_env=profile.tier == "cloud",
            ) as client:
                response = client.post(_chat_endpoint(profile), headers=headers, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            if budget_s <= profile.timeout_s and (self._monotonic() - start >= budget_s):
                raise _LatencyBudgetExceeded("model response exceeded its latency budget") from exc
            raise
        latency_ms = (self._monotonic() - start) * 1000.0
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
