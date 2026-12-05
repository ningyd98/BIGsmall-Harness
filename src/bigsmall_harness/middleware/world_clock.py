"""Non-pausing World-Clock and NetworkInjector middleware (BIGsmall SIM_TIME_V1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from bigsmall_harness.core.clock import (
    ClockDomain,
    ensure_hardware_clock_domain,
    ensure_same_clock_domain,
)
from bigsmall_harness.core.network import NetworkInjector, NetworkSchedule
from bigsmall_harness.middleware.base import (
    ActionContext,
    HarnessMiddleware,
    MiddlewareDecision,
)
from bigsmall_harness.schemas import ObservationPayload, StepFeedback


class HoldTransport(Protocol):
    def hold(self, episode_id: str, duration_s: float) -> StepFeedback: ...


@dataclass(frozen=True)
class WaitAccounting:
    network_wait_s: float
    inference_wait_s: float
    total_hold_s: float
    dropped: bool = False
    drop_reason: str | None = None
    env_done: bool = False


class WorldClockMiddleware(HarnessMiddleware):
    """Advances physical simulation during remote thinking and network delays.

    Directly operationalizes BIGsmall Decision A (SIM_TIME_V1) and addresses SenseNova's
    Principle 3 ("A World That Keeps Running").
    """

    name = "world_clock"

    def __init__(
        self,
        *,
        clock_domain: ClockDomain = "SIM_TIME_V1",
        pause_world_during_thinking: bool = False,
        network_schedule: NetworkSchedule | None = None,
        is_real_robot: bool = False,
    ) -> None:
        if is_real_robot:
            ensure_hardware_clock_domain(clock_domain)
        self._clock_domain = clock_domain
        self._pause = pause_world_during_thinking
        self._schedule = network_schedule
        self._accumulated_network_s = 0.0
        self._accumulated_inference_s = 0.0
        self._pending_wait_s = 0.0
        self._injector: NetworkInjector | None = None
        if network_schedule is not None:
            self._injector = NetworkInjector(network_schedule, wait=self._accumulate_network_wait)

    def _accumulate_network_wait(self, dt_s: float) -> None:
        if math.isfinite(dt_s) and dt_s > 0:
            self._pending_wait_s += dt_s

    @property
    def total_network_wait_s(self) -> float:
        return self._accumulated_network_s

    @property
    def total_inference_wait_s(self) -> float:
        return self._accumulated_inference_s

    def before_action(self, ctx: ActionContext) -> MiddlewareDecision:
        try:
            ensure_same_clock_domain(self._clock_domain, ctx.observation.clock_domain)
            if ctx.source_observation is not None:
                ensure_same_clock_domain(self._clock_domain, ctx.source_observation.clock_domain)
        except ValueError as exc:
            return MiddlewareDecision(
                middleware=self.name,
                outcome="SAFE_STOP",
                reasons=(str(exc),),
            )
        return MiddlewareDecision(middleware=self.name, outcome="ALLOW")

    def advance_for_remote_call(
        self,
        client: HoldTransport,
        *,
        episode_id: str,
        sent_bytes: int,
        received_bytes: int,
        inference_wall_s: float,
    ) -> tuple[WaitAccounting, ObservationPayload | None]:
        """Inject seeded RTT/loss and real inference latency as physical hold steps."""
        self._pending_wait_s = 0.0
        dropped = False
        drop_reason: str | None = None

        if self._injector is not None:
            try:
                transfer = self._injector.begin(max(0, sent_bytes))
                self._injector.finish(transfer, max(0, received_bytes))
            except TimeoutError as exc:
                dropped = True
                drop_reason = str(exc)

        net_wait = self._pending_wait_s
        inf_wait = max(0.0, float(inference_wall_s)) if not dropped else 0.0
        self._accumulated_network_s += net_wait
        self._accumulated_inference_s += inf_wait
        total_hold = 0.0 if self._pause else (net_wait + inf_wait)

        latest_obs: ObservationPayload | None = None
        env_done = False
        if total_hold > 0.0:
            fb = client.hold(episode_id, total_hold)
            latest_obs = fb.observation
            env_done = bool(fb.done)

        return (
            WaitAccounting(
                network_wait_s=round(net_wait, 6),
                inference_wait_s=round(inf_wait, 6),
                total_hold_s=round(total_hold, 6),
                dropped=dropped,
                drop_reason=drop_reason,
                env_done=env_done,
            ),
            latest_obs,
        )
