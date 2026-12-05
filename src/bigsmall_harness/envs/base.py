"""Benchmark-neutral environment adapter boundary (strict online/offline split)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    ObservationPayload,
    StepFeedback,
)


@dataclass(frozen=True)
class OfflineEvaluation:
    """Private ground-truth verdict returned only to the evaluator after episode end."""

    physical_success: bool
    score: float
    safety_violation: bool = False
    failure_reason: str | None = None
    native_metrics: dict[str, Any] = field(default_factory=dict)


class EnvAdapter(ABC):
    """Unified simulator/benchmark adapter. Online methods must never expose ground truth."""

    @abstractmethod
    def manifest(self) -> BenchmarkManifestV1:
        """Return the immutable manifest describing tasks, channels, and capabilities."""

    @abstractmethod
    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        """Reset environment for (task_id, seed) and return initial online observation."""

    @abstractmethod
    def observe(self) -> ObservationPayload:
        """Capture a fresh online-only observation without advancing robot motion."""

    @abstractmethod
    def step(self, action: ActionPayload) -> StepFeedback:
        """Execute an action in the environment and return online feedback."""

    @abstractmethod
    def hold(self, duration_s: float) -> StepFeedback:
        """Advance physics while holding current posture (non-pausing world clock)."""

    @abstractmethod
    def evaluate_offline(self) -> OfflineEvaluation:
        """Compute independent physical success using private simulator state."""

    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Handle benchmark-neutral read-only queries (e.g., workspace bounds, camera info)."""
        del params
        raise KeyError(f"unsupported benchmark query: {name!r}")

    def stop_episode(self) -> OfflineEvaluation:
        """Finalize episode and return independent offline evaluation."""
        return self.evaluate_offline()

    def close(self) -> None:  # noqa: B027
        """Release simulator resources cleanly."""
