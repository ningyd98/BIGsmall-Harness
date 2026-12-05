"""Isolated loopback HTTP benchmark service and client (zero-Docker structural isolation)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.protocols.transport import BenchmarkClient, EnvelopeDispatcher
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    InteractionEnvelopeV1,
    ObservationPayload,
    StepFeedback,
)


class BenchmarkHttpServer:
    """Thread-safe HTTP server exposing /health, /manifest, and /envelope."""

    def __init__(
        self,
        adapter: EnvAdapter,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
    ) -> None:
        self._dispatcher = EnvelopeDispatcher(adapter)
        self._lock = threading.Lock()
        self._auth_token = auth_token
        self._host = host
        self._server = ThreadingHTTPServer((host, port), self._build_handler())
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        dispatcher = self._dispatcher
        lock = self._lock
        expected_token = self._auth_token

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                del format, args

            def _authorized(self) -> bool:
                if not expected_token:
                    return True
                header = self.headers.get("Authorization", "")
                return header == f"Bearer {expected_token}"

            def _send_json(self, status: int, data: dict[str, Any]) -> None:
                body = json.dumps(data, sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "benchmark": dispatcher.manifest.benchmark},
                    )
                    return
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                if self.path == "/manifest":
                    self._send_json(
                        HTTPStatus.OK,
                        dispatcher.manifest.model_dump(mode="json"),
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                if self.path != "/envelope":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    env = InteractionEnvelopeV1.model_validate_json(raw)
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_envelope", "detail": str(exc)},
                    )
                    return
                with lock:
                    response = dispatcher.handle(env)
                self._send_json(HTTPStatus.OK, response.model_dump(mode="json"))

        return _Handler

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.base_url
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def serve_forever(self) -> None:
        self._server.serve_forever(poll_interval=0.1)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._dispatcher.close()


class HttpBenchmarkClient(BenchmarkClient):
    """HTTP transport client communicating strictly via InteractionEnvelopeV1 JSON."""

    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._auth_token = auth_token
        self._timeout_s = timeout_s
        self._cached_manifest: BenchmarkManifestV1 | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        return headers

    def _request_json(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=data,
            headers=self._headers(),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {path}: {detail}") from exc
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"unexpected non-object response from {path}")
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def manifest(self) -> BenchmarkManifestV1:
        if self._cached_manifest is None:
            self._cached_manifest = BenchmarkManifestV1.model_validate(
                self._request_json("GET", "/manifest")
            )
        return self._cached_manifest

    def _post_envelope(self, envelope: InteractionEnvelopeV1) -> InteractionEnvelopeV1:
        raw = self._request_json("POST", "/envelope", envelope.model_dump(mode="json"))
        resp = InteractionEnvelopeV1.model_validate(raw)
        if resp.kind == "error":
            raise RuntimeError(f"{resp.payload.get('code')}: {resp.payload.get('message')}")
        return resp

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        m = self.manifest()
        resp = self._post_envelope(
            InteractionEnvelopeV1(
                kind="task",
                benchmark=m.benchmark,
                episode_id=episode_id,
                clock_domain=m.clock_domain,
                payload={"task_id": task_id, "seed": seed},
            )
        )
        return ObservationPayload.model_validate(resp.payload["observation"])

    def step(self, episode_id: str, action: ActionPayload) -> StepFeedback:
        m = self.manifest()
        resp = self._post_envelope(
            InteractionEnvelopeV1(
                kind="action",
                benchmark=m.benchmark,
                episode_id=episode_id,
                clock_domain=m.clock_domain,
                payload={"action": action.model_dump(mode="json")},
            )
        )
        return StepFeedback.model_validate(resp.payload["feedback"])

    def hold(self, episode_id: str, duration_s: float) -> StepFeedback:
        m = self.manifest()
        resp = self._post_envelope(
            InteractionEnvelopeV1(
                kind="hold",
                benchmark=m.benchmark,
                episode_id=episode_id,
                clock_domain=m.clock_domain,
                payload={"duration_s": duration_s},
            )
        )
        return StepFeedback.model_validate(resp.payload["feedback"])

    def query(
        self, episode_id: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        m = self.manifest()
        resp = self._post_envelope(
            InteractionEnvelopeV1(
                kind="benchmark_query",
                benchmark=m.benchmark,
                episode_id=episode_id,
                clock_domain=m.clock_domain,
                payload={"name": name, "params": params or {}},
            )
        )
        result = resp.payload.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("query response must be a dict")
        return result

    def stop_episode(self, episode_id: str) -> OfflineEvaluation:
        m = self.manifest()
        resp = self._post_envelope(
            InteractionEnvelopeV1(
                kind="episode_stop",
                benchmark=m.benchmark,
                episode_id=episode_id,
                clock_domain=m.clock_domain,
                payload={},
            )
        )
        return OfflineEvaluation(
            physical_success=bool(resp.payload["physical_success"]),
            score=float(resp.payload["score"]),
            safety_violation=bool(resp.payload.get("safety_violation", False)),
            failure_reason=resp.payload.get("failure_reason"),
            native_metrics=dict(resp.payload.get("native_metrics", {})),
        )
