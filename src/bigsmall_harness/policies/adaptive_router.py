"""Zero-ground-truth adaptive cloud/edge routing for M8."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

RouteTier = Literal["local", "cloud"]


@dataclass(frozen=True)
class RouteFeatures:
    n_objects: int
    instruction_complexity: float
    obs_confidence: float
    bimanual_coupling: bool
    multi_step: bool
    relative_constraint: bool
    negation_or_reinstruction: bool
    composite_history: bool
    residual_improvement: float | None = None

    @property
    def complexity(self) -> float:
        object_term = min(1.0, self.n_objects / 6.0)
        score = (
            0.24 * object_term
            + 0.34 * self.instruction_complexity
            + 0.22 * (1.0 - self.obs_confidence)
            + 0.30 * float(self.bimanual_coupling)
            + 0.10 * float(self.multi_step)
        )
        if self.relative_constraint:
            score += 0.06
        if self.negation_or_reinstruction:
            score += 0.08
        if self.composite_history:
            score += 0.10
        return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class RouteDecision:
    tier: RouteTier
    complexity: float
    reason: str
    early_escalation: bool = False


class AdaptiveRouterPolicy:
    """Pure policy: route on online observations and instruction semantics only."""

    def __init__(
        self,
        *,
        offload_threshold: float = 0.48,
        confidence_threshold: float = 0.55,
        early_escalation_residual_ratio: float = 0.65,
    ) -> None:
        self.offload_threshold = offload_threshold
        self.confidence_threshold = confidence_threshold
        self.early_escalation_residual_ratio = early_escalation_residual_ratio

    @staticmethod
    def extract(
        *,
        scene_id: str,
        instruction: str,
        observation: Any,
        composite_history: bool = False,
        residual_improvement: float | None = None,
    ) -> RouteFeatures:
        metadata = getattr(observation, "metadata", {}) or {}
        entities = metadata.get("online_entities", {})
        n_objects = len(entities) if isinstance(entities, dict) else len(entities)
        confidences: list[float] = []
        if isinstance(entities, dict):
            for value in entities.values():
                if isinstance(value, dict) and isinstance(value.get("confidence"), (int, float)):
                    confidences.append(float(value["confidence"]))
        obs_confidence = (
            max(0.0, min(1.0, sum(confidences) / len(confidences))) if confidences else 1.0
        )
        text = instruction.lower()
        multi_step = bool(
            re.search(r"(然后|接着|最后|再|并且|同时|先|after|then|finally|and then)", text)
        )
        relative = bool(
            re.search(r"(左|右|上|下|旁|相对|旁边|上面|下面|left|right|above|below|next to)", text)
        )
        negation = bool(re.search(r"(不要|除了|不|别|not|except|without|instead)", text))
        del scene_id  # routing is feature-based, never scene-ID based
        metadata = getattr(observation, "metadata", {}) or {}
        arms = metadata.get("arms", ())
        bimanual = (
            metadata.get("scene_family") == "dual_arm"
            or (isinstance(arms, (list, tuple)) and len(arms) >= 2)
            or bool(re.search(r"(双臂|双手|同时抓|bimanual|both arms|dual-arm)", text))
        )
        complexity = 0.0
        complexity += 0.35 if multi_step else 0.0
        complexity += 0.25 if relative else 0.0
        complexity += 0.25 if negation else 0.0
        complexity += 0.15 if bimanual else 0.0
        return RouteFeatures(
            n_objects=n_objects,
            instruction_complexity=min(1.0, complexity),
            obs_confidence=obs_confidence,
            bimanual_coupling=bimanual,
            multi_step=multi_step,
            relative_constraint=relative,
            negation_or_reinstruction=negation,
            composite_history=composite_history,
            residual_improvement=residual_improvement,
        )

    def decide_initial(self, features: RouteFeatures) -> RouteDecision:
        # Dual-arm tasks are latency-critical and the local 4B route/compiler
        # has demonstrated competence on them; keep them local unless perception
        # is catastrophically degraded, and let validation escalate on failure.
        if features.bimanual_coupling and features.obs_confidence >= 0.35:
            return RouteDecision(
                "local",
                features.complexity,
                f"bimanual_local_latency conf={features.obs_confidence:.2f}",
            )
        if features.obs_confidence < self.confidence_threshold:
            return RouteDecision(
                "cloud",
                features.complexity,
                f"low_confidence={features.obs_confidence:.2f}",
            )
        if features.complexity < self.offload_threshold and not features.composite_history:
            return RouteDecision(
                "local",
                features.complexity,
                f"complexity={features.complexity:.2f}<threshold",
            )
        return RouteDecision(
            "cloud",
            features.complexity,
            f"complexity={features.complexity:.2f}>=threshold",
        )

    def decide_escalation(
        self,
        *,
        tier: RouteTier,
        schema_valid: bool,
        ledger_valid: bool,
        effect_failed: bool,
        residual_improvement: float | None,
        consecutive_failures: int,
    ) -> RouteDecision:
        if tier == "cloud":
            return RouteDecision("cloud", 1.0, "already_cloud")
        if not schema_valid:
            return RouteDecision("cloud", 1.0, "local_schema_reject")
        if not ledger_valid:
            return RouteDecision("cloud", 1.0, "local_ledger_reject")
        if effect_failed:
            return RouteDecision("cloud", 1.0, "local_effect_failed")
        if (
            residual_improvement is not None
            and residual_improvement < self.early_escalation_residual_ratio
        ):
            return RouteDecision(
                "cloud",
                1.0,
                f"early_escalation_residual={residual_improvement:.2f}",
                early_escalation=True,
            )
        if consecutive_failures >= 2:
            return RouteDecision("cloud", 1.0, "consecutive_failures>=2")
        return RouteDecision("local", 0.0, "local_retry")
