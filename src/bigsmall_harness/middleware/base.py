"""Composable middleware pipeline wrapping BIGsmall's cloud-edge safety and recovery stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from bigsmall_harness.schemas import (
    ActionPayload,
    ObservationPayload,
    StepFeedback,
)

MiddlewareOutcome = Literal[
    "ALLOW",
    "MODIFY",
    "REJECT",
    "LOCAL_RECOVER",
    "ESCALATE_CLOUD",
    "SAFE_STOP",
]


@dataclass(frozen=True)
class MiddlewareDecision:
    middleware: str
    outcome: MiddlewareOutcome
    reasons: tuple[str, ...] = ()
    modified_action: ActionPayload | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionContext:
    episode_id: str
    task_id: str
    observation: ObservationPayload
    action: ActionPayload
    source_observation: ObservationPayload | None = None
    geometric_error_bound_m: float | None = None
    motion_bound_m_s: float | None = None
    cloud_requests_used: int = 0
    edge_requests_used: int = 0
    tokens_used: int = 0
    local_retries_used: int = 0
    recovery_deadline_sim_s: float = 120.0
    arm_id: str | None = None
    target_entity_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class HarnessMiddleware:
    """Lifecycle hooks around planning waits, action admission, and post-step verification."""

    name: str = "middleware"

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        del ctx
        return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

    def after_step(self, ctx: ActionContext, feedback: StepFeedback) -> MiddlewareDecision:
        del ctx, feedback
        return MiddlewareDecision(middleware=self.name, outcome="ALLOW")


class MiddlewarePipeline:
    """Deterministic ordered middleware chain with fail-closed admission semantics."""

    def __init__(self, middlewares: tuple[HarnessMiddleware, ...] = ()) -> None:
        self._middlewares = tuple(middlewares)

    @property
    def middlewares(self) -> tuple[HarnessMiddleware, ...]:
        return self._middlewares

    def run_before_action(
        self, ctx: ActionContext
    ) -> tuple[ActionPayload, list[MiddlewareDecision], MiddlewareDecision]:
        current = ctx.action
        decisions: list[MiddlewareDecision] = []
        for mw in self._middlewares:
            ctx.action = current
            decision = mw.before_action(ctx)
            decisions.append(decision)
            if decision.outcome == "MODIFY" and decision.modified_action is not None:
                current = decision.modified_action
                continue
            if decision.outcome != "ALLOW":
                return current, decisions, decision
        return current, decisions, MiddlewareDecision(middleware="pipeline", outcome="ALLOW")

    def run_after_step(
        self, ctx: ActionContext, feedback: StepFeedback
    ) -> list[MiddlewareDecision]:
        decisions: list[MiddlewareDecision] = []
        for mw in self._middlewares:
            decisions.append(mw.after_step(ctx, feedback))
        return decisions
