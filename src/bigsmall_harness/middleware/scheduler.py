"""Event-driven Cloud-Edge Scheduler middleware (PCSC / ETEAC / AUTO + budget guardrails)."""

from __future__ import annotations

from typing import Literal

from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
)

CollaborationMode = Literal["PCSC", "ETEAC", "AUTO", "CLOUD_ONLY"]


class CloudEdgeSchedulerMiddleware(HarnessMiddleware):
    """Enforces cloud/token budgets and exposes PCSC/ETEAC/AUTO supervision cadence."""

    name = "cloud_edge_scheduler"

    def __init__(
        self,
        *,
        mode: CollaborationMode = "ETEAC",
        supervision_period_s: float = 5.0,
        max_cloud_calls: int = 20,
        max_tokens: int = 500_000,
    ) -> None:
        self._mode = mode
        self._period_s = supervision_period_s
        self._max_cloud_calls = max_cloud_calls
        self._max_tokens = max_tokens
        self._last_cloud_sim_s: float = -1e9

    @property
    def mode(self) -> CollaborationMode:
        return self._mode

    def should_invoke_cloud(
        self,
        *,
        sim_time_s: float,
        has_plan: bool,
        event_triggered: bool,
        cloud_calls_used: int,
    ) -> bool:
        if cloud_calls_used >= self._max_cloud_calls:
            return False
        if not has_plan:
            return True
        if self._mode == "CLOUD_ONLY":
            return True
        if self._mode == "PCSC":
            return (sim_time_s - self._last_cloud_sim_s) >= self._period_s
        # ETEAC and AUTO only escalate to cloud on unrecovered events.
        return event_triggered

    def record_cloud_call(self, sim_time_s: float) -> None:
        self._last_cloud_sim_s = sim_time_s

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        if ctx.cloud_requests_used > self._max_cloud_calls:
            return MiddlewareDecision(
                middleware=self.name,
                outcome="SAFE_STOP",
                reasons=("CLOUD_REQUEST_BUDGET_EXCEEDED",),
                metadata={
                    "used": ctx.cloud_requests_used,
                    "limit": self._max_cloud_calls,
                },
            )
        if ctx.tokens_used > self._max_tokens:
            return MiddlewareDecision(
                middleware=self.name,
                outcome="SAFE_STOP",
                reasons=("TOKEN_BUDGET_EXCEEDED",),
                metadata={"used": ctx.tokens_used, "limit": self._max_tokens},
            )
        return MiddlewareDecision(
            middleware=self.name,
            outcome="ALLOW",
            metadata={"mode": self._mode},
        )
