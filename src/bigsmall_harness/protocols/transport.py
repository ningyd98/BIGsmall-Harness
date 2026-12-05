"""Benchmark-side and client-side protocol abstractions over InteractionEnvelopeV1."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    InteractionEnvelopeV1,
    ObservationPayload,
    StepFeedback,
)

OBSERVATION_QUERY = "__bigsmall_observe_v1__"


class BenchmarkClient(ABC):
    """Transport-agnostic client consumed by EmbodiedAgent and HarnessEvalRunner."""

    @abstractmethod
    def manifest(self) -> BenchmarkManifestV1:
        """Fetch benchmark manifest."""

    @abstractmethod
    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        """Start an episode and return initial online observation."""

    @abstractmethod
    def step(self, episode_id: str, action: ActionPayload) -> StepFeedback:
        """Send an action envelope and return online step feedback."""

    @abstractmethod
    def hold(self, episode_id: str, duration_s: float) -> StepFeedback:
        """Advance physics while holding posture during thinking/network latency."""

    def observe(self, episode_id: str) -> ObservationPayload:
        """通过既有只读查询信封获取最新在线观测。"""
        return ObservationPayload.model_validate(self.query(episode_id, OBSERVATION_QUERY))

    @abstractmethod
    def query(
        self, episode_id: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run a read-only benchmark query."""

    @abstractmethod
    def stop_episode(self, episode_id: str) -> OfflineEvaluation:
        """Stop episode and receive private offline physical evaluation."""

    def close(self) -> None:  # noqa: B027
        """Clean up transport resources."""


class EnvelopeDispatcher:
    """Server-side dispatcher translating InteractionEnvelopeV1 calls to an EnvAdapter."""

    def __init__(self, adapter: EnvAdapter) -> None:
        self._adapter = adapter
        self._manifest = adapter.manifest()

    @property
    def manifest(self) -> BenchmarkManifestV1:
        return self._manifest

    def handle(self, envelope: InteractionEnvelopeV1) -> InteractionEnvelopeV1:
        benchmark = self._manifest.benchmark
        ep_id = envelope.episode_id
        try:
            if envelope.kind == "task":
                obs = self._adapter.start_episode(
                    task_id=str(envelope.payload["task_id"]),
                    seed=int(envelope.payload["seed"]),
                    episode_id=ep_id,
                )
                return InteractionEnvelopeV1(
                    kind="start_result",
                    benchmark=benchmark,
                    episode_id=ep_id,
                    request_id=envelope.request_id,
                    clock_domain=obs.clock_domain,
                    sim_time_s=obs.sim_time_s,
                    wall_time_s=obs.wall_time_s,
                    payload={"observation": obs.model_dump(mode="json")},
                )
            if envelope.kind == "action":
                action = ActionPayload.model_validate(envelope.payload["action"])
                fb = self._adapter.step(action)
                return InteractionEnvelopeV1(
                    kind="step_result",
                    benchmark=benchmark,
                    episode_id=ep_id,
                    request_id=envelope.request_id,
                    clock_domain=self._manifest.clock_domain,
                    sim_time_s=fb.sim_time_s,
                    payload={"feedback": fb.model_dump(mode="json")},
                )
            if envelope.kind == "hold":
                duration_s = float(envelope.payload["duration_s"])
                fb = self._adapter.hold(duration_s)
                return InteractionEnvelopeV1(
                    kind="step_result",
                    benchmark=benchmark,
                    episode_id=ep_id,
                    request_id=envelope.request_id,
                    clock_domain=self._manifest.clock_domain,
                    sim_time_s=fb.sim_time_s,
                    payload={"feedback": fb.model_dump(mode="json")},
                )
            if envelope.kind == "benchmark_query":
                name = str(envelope.payload["name"])
                if name == OBSERVATION_QUERY:
                    observation = self._adapter.observe()
                    if observation.episode_id != ep_id:
                        raise ValueError("观测所属回合与请求不一致")
                    result = observation.model_dump(mode="json")
                else:
                    result = self._adapter.query(name, envelope.payload.get("params"))
                return InteractionEnvelopeV1(
                    kind="query_result",
                    benchmark=benchmark,
                    episode_id=ep_id,
                    request_id=envelope.request_id,
                    clock_domain=self._manifest.clock_domain,
                    payload={"result": result},
                )
            if envelope.kind == "episode_stop":
                ev = self._adapter.stop_episode()
                return InteractionEnvelopeV1(
                    kind="evaluation_result",
                    benchmark=benchmark,
                    episode_id=ep_id,
                    request_id=envelope.request_id,
                    clock_domain=self._manifest.clock_domain,
                    payload={
                        "physical_success": ev.physical_success,
                        "score": ev.score,
                        "safety_violation": ev.safety_violation,
                        "failure_reason": ev.failure_reason,
                        "native_metrics": ev.native_metrics,
                    },
                )
            return InteractionEnvelopeV1(
                kind="error",
                benchmark=benchmark,
                episode_id=ep_id,
                request_id=envelope.request_id,
                clock_domain=self._manifest.clock_domain,
                payload={"code": "UNSUPPORTED_ENVELOPE_KIND", "message": envelope.kind},
            )
        except Exception as exc:  # noqa: BLE001
            return InteractionEnvelopeV1(
                kind="error",
                benchmark=benchmark,
                episode_id=ep_id,
                request_id=envelope.request_id,
                clock_domain=self._manifest.clock_domain,
                payload={"code": type(exc).__name__, "message": str(exc)},
            )

    def close(self) -> None:  # noqa: B027
        self._adapter.close()


class InProcessBenchmarkClient(BenchmarkClient):
    """Direct in-process client routing through EnvelopeDispatcher for schema parity."""

    def __init__(self, adapter: EnvAdapter) -> None:
        self._dispatcher = EnvelopeDispatcher(adapter)

    def manifest(self) -> BenchmarkManifestV1:
        return self._dispatcher.manifest

    def _send(self, env: InteractionEnvelopeV1) -> InteractionEnvelopeV1:
        resp = self._dispatcher.handle(env)
        if resp.kind == "error":
            raise RuntimeError(f"{resp.payload.get('code')}: {resp.payload.get('message')}")
        return resp

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        resp = self._send(
            InteractionEnvelopeV1(
                kind="task",
                benchmark=self._dispatcher.manifest.benchmark,
                episode_id=episode_id,
                clock_domain=self._dispatcher.manifest.clock_domain,
                payload={"task_id": task_id, "seed": seed},
            )
        )
        return ObservationPayload.model_validate(resp.payload["observation"])

    def step(self, episode_id: str, action: ActionPayload) -> StepFeedback:
        resp = self._send(
            InteractionEnvelopeV1(
                kind="action",
                benchmark=self._dispatcher.manifest.benchmark,
                episode_id=episode_id,
                clock_domain=self._dispatcher.manifest.clock_domain,
                payload={"action": action.model_dump(mode="json")},
            )
        )
        return StepFeedback.model_validate(resp.payload["feedback"])

    def hold(self, episode_id: str, duration_s: float) -> StepFeedback:
        resp = self._send(
            InteractionEnvelopeV1(
                kind="hold",
                benchmark=self._dispatcher.manifest.benchmark,
                episode_id=episode_id,
                clock_domain=self._dispatcher.manifest.clock_domain,
                payload={"duration_s": duration_s},
            )
        )
        return StepFeedback.model_validate(resp.payload["feedback"])

    def query(
        self, episode_id: str, name: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        resp = self._send(
            InteractionEnvelopeV1(
                kind="benchmark_query",
                benchmark=self._dispatcher.manifest.benchmark,
                episode_id=episode_id,
                clock_domain=self._dispatcher.manifest.clock_domain,
                payload={"name": name, "params": params or {}},
            )
        )
        result = resp.payload.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("benchmark query response must be a JSON object")
        return result

    def stop_episode(self, episode_id: str) -> OfflineEvaluation:
        resp = self._send(
            InteractionEnvelopeV1(
                kind="episode_stop",
                benchmark=self._dispatcher.manifest.benchmark,
                episode_id=episode_id,
                clock_domain=self._dispatcher.manifest.clock_domain,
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

    def close(self) -> None:  # noqa: B027
        self._dispatcher.close()
