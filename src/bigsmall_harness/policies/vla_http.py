"""Bounded HTTP inference, per-step chunk consumption, and a local test server."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, Self
from uuid import uuid4

import httpx

from bigsmall_harness.policies.base import (
    FastPolicy,
    PolicyCapabilities,
    PolicyGoal,
    PolicyRequest,
    PolicyStepOutput,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

type ProtocolAdapter = Literal["bigsmall_v1", "lerobot_http", "openvla_http"]
type ActionDecoder = Callable[[list[float]], ActionPayload]
type ChunkContext = tuple[str, str, PolicyGoal | None]

_PROTOCOLS = ("bigsmall_v1", "lerobot_http", "openvla_http")
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_STEPS = 256


class VLAHttpPolicyClient(FastPolicy):
    """Adapt /predict JSON bridges for VLA models to typed Harness actions.

    Vector responses use the bridge's Cartesian XYZ deltas in metres. Supply
    action_decoder for other action layouts with an explicit state conversion.
    """

    capabilities = PolicyCapabilities(image_input=True, chunk_output=True)

    def __init__(
        self,
        url: str,
        *,
        protocol_adapter: ProtocolAdapter = "bigsmall_v1",
        timeout_s: float = 0.05,
        action_decoder: ActionDecoder | None = None,
    ) -> None:
        if protocol_adapter not in _PROTOCOLS:
            raise ValueError(f"未知 HTTP 策略协议：{protocol_adapter}")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("timeout_s 必须是有限正数")
        self.url = url.rstrip("/")
        address = httpx.URL(self.url)
        if (
            address.scheme not in ("http", "https")
            or not address.host
            or address.query
            or address.fragment
        ):
            raise ValueError("策略 URL 必须使用 http:// 或 https://，且无查询或片段")
        self.protocol_adapter = protocol_adapter
        self.timeout_s = timeout_s
        self._action_decoder = action_decoder
        self._runner = asyncio.Runner()
        self._http = httpx.AsyncClient(timeout=timeout_s, trust_env=False)
        self._prediction_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._queue: deque[ActionPayload] = deque()
        self._context: ChunkContext | None = None
        self._generation = 0
        self._confidence = 1.0
        self._source: ObservationPayload | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def reset(self) -> None:
        with self._cache_lock:
            self._context = None
            self._queue.clear()
            self._source = None
            self._generation += 1

    def close(self) -> None:
        with self._prediction_lock:
            if self._closed:
                return
            self._closed = True
            self._runner.run(self._http.aclose())
            self._runner.close()
        self.reset()

    async def _exchange(self, method: str, path: str, body: dict[str, Any] | None) -> object:
        async with asyncio.timeout(self.timeout_s):
            async with self._http.stream(method, self.url + path, json=body) as response:
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > _MAX_JSON_BYTES:
                        raise ValueError("策略响应超出大小上限")
            return json.loads(data)

    def health(self) -> bool:
        if self._closed:
            return False
        try:
            # A health request must not delay or contend for a policy inference.
            with httpx.Client(timeout=self.timeout_s, trust_env=False) as client:
                response = client.get(self.url + "/health")
                response.raise_for_status()
                result = response.json()
            return isinstance(result, dict) and (
                result.get("status") in ("ok", "healthy", "ready") or result.get("ok") is True
            )
        except (httpx.HTTPError, ValueError):
            return False

    def _encode(self, request: PolicyRequest) -> dict[str, Any]:
        obs = request.observation
        if self.protocol_adapter == "bigsmall_v1":
            return {"schema_version": 1, **request.model_dump(mode="json")}
        instruction = request.goal.subgoal if request.goal else request.task_text
        images = {c.camera_id: c.rgb_png_base64 for c in obs.cameras if c.rgb_png_base64}
        state = [*obs.tcp_pose, float(obs.gripper_open)]
        if self.protocol_adapter == "lerobot_http":
            return {
                "task": instruction,
                "observation": {
                    "observation.state": state,
                    **{f"observation.images.{name}": image for name, image in images.items()},
                },
            }
        return {
            "instruction": instruction,
            "image": next(iter(images.values()), None),
            "state": state,
        }

    def _decode_action(self, value: object) -> ActionPayload:
        if isinstance(value, dict):
            action = ActionPayload.model_validate({"action_id": str(uuid4()), **value})
        elif isinstance(value, list) and all(
            type(x) in (int, float) and math.isfinite(x) for x in value
        ):
            if self._action_decoder is not None:
                action = self._action_decoder([float(x) for x in value])
            elif len(value) == 3:
                action = ActionPayload(
                    action_id=str(uuid4()),
                    kind="directional_delta",
                    delta_pose=(value[0], value[1], value[2]),
                    expected_duration_s=0.05,
                )
            else:
                raise ValueError("非 XYZ 策略动作向量需要显式 action_decoder")
        else:
            raise ValueError("HTTP 策略动作格式无效")

        if action.kind not in ("directional_delta", "eef_pose", "hold", "observe", "stop"):
            raise ValueError("HTTP 策略只能生成基础动作，技能及代码由应用规划器审批")
        if any(
            (
                action.skill_name,
                action.target_object,
                action.chunk,
                action.code_source,
                action.irreversible,
                action.preconditions,
                action.effects,
            )
        ) or action.params.keys() - {"tcp_velocity", "joint_velocity"}:
            raise ValueError("HTTP 基础动作含有未经解释的技能或参数")
        has_target = action.target_pose is not None
        has_delta = action.delta_pose is not None
        if (
            has_target != (action.kind == "eef_pose")
            or has_delta != (action.kind == "directional_delta")
            or (action.hold_duration_s is not None and action.kind != "hold")
        ):
            raise ValueError("HTTP 基础动作与其运动字段不匹配")
        coords = (action.delta_pose or ()) + (action.target_pose or ())
        if not all(math.isfinite(value) for value in coords):
            raise ValueError("HTTP 策略动作坐标必须是有限数")
        return action

    def _decode(self, payload: object) -> tuple[deque[ActionPayload], float]:
        if isinstance(payload, dict):
            chunk = payload.get("action_chunk", payload.get("actions"))
            if chunk is None and "action" in payload:
                chunk = [payload["action"]]
            confidence = payload.get("confidence", 1.0)
        elif isinstance(payload, list):
            chunk = payload if payload and isinstance(payload[0], (list, dict)) else [payload]
            confidence = 1.0
        else:
            raise ValueError("HTTP 策略响应必须是 JSON 对象或动作数组")
        if not isinstance(chunk, list) or not 1 <= len(chunk) <= _MAX_CHUNK_STEPS:
            raise ValueError("HTTP 策略动作块长度无效")
        if type(confidence) not in (int, float) or not 0.0 <= confidence <= 1.0:
            raise ValueError("HTTP 策略置信度必须位于 [0, 1]")
        return deque(self._decode_action(item) for item in chunk), float(confidence)

    def predict(self, request: PolicyRequest) -> PolicyStepOutput:
        with self._prediction_lock:
            if self._closed:
                return PolicyStepOutput(error_code="policy_closed", confidence=0.0)
            return self._predict_serial(request)

    def _predict_serial(self, request: PolicyRequest) -> PolicyStepOutput:
        started = time.monotonic()
        context = (request.observation.episode_id, request.task_text, request.goal)
        with self._cache_lock:
            if context != self._context:
                self._queue.clear()
                self._source = None
                self._context = context
                self._generation += 1
            if self._queue:
                return PolicyStepOutput(
                    action=self._queue.popleft(),
                    confidence=self._confidence,
                    source_observation=self._source,
                )
            generation = self._generation

        try:
            payload = self._runner.run(self._exchange("POST", "/predict", self._encode(request)))
            actions, confidence = self._decode(payload)
        except (httpx.TimeoutException, TimeoutError):
            return PolicyStepOutput(
                error_code="timeout",
                confidence=0.0,
                inference_ms=(time.monotonic() - started) * 1000,
            )
        except (httpx.HTTPError, ValueError, TypeError, OverflowError):
            return PolicyStepOutput(
                error_code="policy_unavailable",
                confidence=0.0,
                inference_ms=(time.monotonic() - started) * 1000,
            )
        with self._cache_lock:
            if self._generation != generation:
                return PolicyStepOutput(error_code="policy_invalidated", confidence=0.0)
            self._queue = actions
            self._confidence = confidence
            self._source = request.observation
            return PolicyStepOutput(
                action=self._queue.popleft(),
                confidence=confidence,
                source_observation=self._source,
                inference_ms=(time.monotonic() - started) * 1000,
            )


class MockVLAPolicyServer:
    """Deterministic /health and /predict service with injectable response latency."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        protocol_adapter: ProtocolAdapter = "bigsmall_v1",
        chunk_size: int = 4,
        delay_s: float = 0.0,
    ) -> None:
        if protocol_adapter not in _PROTOCOLS:
            raise ValueError(f"未知 HTTP 策略协议：{protocol_adapter}")
        if not 1 <= chunk_size <= _MAX_CHUNK_STEPS:
            raise ValueError("动作块长度必须位于 [1, 256]")
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("delay_s 必须是有限非负数")
        self.protocol_adapter = protocol_adapter
        self.chunk_size = chunk_size
        self.delay_s = delay_s
        self.predict_requests = 0
        self.last_request: dict[str, Any] | None = None
        self.request_received = threading.Event()
        self._host = host
        self._request_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._serving = threading.Event()
        self._server = ThreadingHTTPServer((host, port), self._handler())

    @property
    def url(self) -> str:
        address = "127.0.0.1" if self._host in ("", "0.0.0.0") else self._host
        return f"http://{address}:{self._server.server_port}"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _json(self, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                with contextlib.suppress(OSError):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._json({"status": "ok", "protocol_adapter": mock.protocol_adapter})
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                if self.path != "/predict":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "-1"))
                    if not 0 < size <= _MAX_JSON_BYTES:
                        raise ValueError("invalid request size")
                    payload = json.loads(self.rfile.read(size))
                    if not mock._valid_request(payload):
                        raise ValueError("request does not match the configured adapter")
                except (ValueError, TypeError):
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                with mock._request_lock:
                    mock.predict_requests += 1
                    mock.last_request = payload
                    mock.request_received.set()
                time.sleep(mock.delay_s)
                self._json(mock._sample_response())

        return Handler

    def _valid_request(self, payload: object) -> bool:
        if not isinstance(payload, dict):
            return False
        keys = {
            "bigsmall_v1": {"schema_version", "observation", "task_text", "world_state"},
            "lerobot_http": {"task", "observation"},
            "openvla_http": {"instruction", "image", "state"},
        }
        return keys[self.protocol_adapter] <= payload.keys()

    def _sample_response(self) -> dict[str, Any]:
        deltas = [[step / 1000, 0, 0] for step in range(1, self.chunk_size + 1)]
        if self.protocol_adapter == "lerobot_http":
            return {"actions": deltas, "confidence": 0.99}
        if self.protocol_adapter == "openvla_http":
            return {"action": deltas[0]} if self.chunk_size == 1 else {"action_chunk": deltas}
        return {
            "action_chunk": [
                {"kind": "directional_delta", "delta_pose": delta, "expected_duration_s": 0.05}
                for delta in deltas
            ],
            "confidence": 0.99,
        }

    def serve_forever(self) -> None:
        self._serving.set()
        try:
            self._server.serve_forever(poll_interval=0.01)
        finally:
            self._serving.clear()

    def start(self) -> Self:
        if self._thread is not None or self._serving.is_set():
            raise RuntimeError("Mock VLA 服务已启动")
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        self._serving.wait()
        return self

    def close(self) -> None:
        if self._serving.is_set():
            self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()
