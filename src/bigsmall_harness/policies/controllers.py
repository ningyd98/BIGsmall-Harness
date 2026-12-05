"""Deterministic policies and an interruptible dual-rate loop."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from functools import partial
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import (
    FastPolicy,
    PolicyCapabilities,
    PolicyGoal,
    PolicyRequest,
    PolicyStepOutput,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback

type Observe = Callable[[], tuple[ObservationPayload, WorldState]]
type Dispatch = Callable[[ActionPayload, ObservationPayload], StepFeedback]
type ShouldStop = Callable[[], bool]
type SlowPlan = Callable[[PolicyRequest, str], PolicyGoal | None]
type AuthorizeGoal = Callable[[PolicyGoal, ObservationPayload, WorldState], StepFeedback | None]
type StopReason = Literal[
    "completed", "stopped", "max_steps", "action_rejected", "planner_error", "policy_busy"
]

_STOP_POLL_S = 0.004
_POLICY_RESERVATIONS: set[int] = set()
_POLICY_RESERVATIONS_LOCK = threading.Lock()


def _resolve_target(
    request: PolicyRequest,
) -> tuple[tuple[float, float, float], float] | None:
    goal = request.goal
    if goal is None:
        return None
    if goal.target_pose is not None:
        return goal.target_pose, 1.0
    entity = request.world_state.entities.get(goal.target_object or "")
    if entity is None or entity.position_m is None or entity.confidence == 0.0:
        return None
    return entity.position_m, entity.confidence


class VisualServoPolicy(FastPolicy):
    """Bounded proportional control of the online Cartesian position error."""

    def __init__(
        self, *, gain: float = 0.6, max_delta_m: float = 0.02, tolerance_m: float = 0.005
    ) -> None:
        if not 0 < gain <= 1 or not all(
            math.isfinite(v) and v > 0 for v in (max_delta_m, tolerance_m)
        ):
            raise ValueError("伺服增益须位于 (0, 1]，步长和容差须为有限正数")
        self.gain = gain
        self.max_delta_m = max_delta_m
        self.tolerance_m = tolerance_m

    def predict(self, request: PolicyRequest) -> PolicyStepOutput:
        target = _resolve_target(request)
        if target is None:
            return PolicyStepOutput(error_code="target_unavailable", confidence=0.0)
        pose, confidence = target
        tcp = request.observation.tcp_pose
        dx, dy, dz = pose[0] - tcp[0], pose[1] - tcp[1], pose[2] - tcp[2]
        error = math.hypot(dx, dy, dz)
        if not math.isfinite(error):
            return PolicyStepOutput(error_code="invalid_proprioception", confidence=0.0)
        if error <= self.tolerance_m:
            return PolicyStepOutput(done=True, confidence=confidence)
        scale = min(self.gain, self.max_delta_m / error)
        action = ActionPayload(
            action_id=str(uuid4()),
            kind="directional_delta",
            delta_pose=(dx * scale, dy * scale, dz * scale),
            expected_duration_s=0.05,
        )
        return PolicyStepOutput(action=action, confidence=confidence)


class MoveItMotionPolicy(FastPolicy):
    """Request a non-executing MoveIt preview before returning a Cartesian goal.

    MoveIt's joint waypoints remain preview evidence. The Harness action carries
    the Cartesian target through the application's authorization and dispatch path.
    """

    # The isolated MoveIt graph can spend up to 100 s in startup and planning.
    capabilities = PolicyCapabilities(predict_timeout_s=105.0)

    def __init__(self, *, plan_preview: Callable[[ActionPayload], StepFeedback]) -> None:
        self._plan_preview = plan_preview

    def predict(self, request: PolicyRequest) -> PolicyStepOutput:
        started = time.monotonic()
        target = _resolve_target(request)
        if target is None:
            return PolicyStepOutput(error_code="target_unavailable", confidence=0.0)
        pose, confidence = target
        observation = request.observation
        action = ActionPayload(
            action_id=str(uuid4()),
            kind="eef_pose",
            target_pose=pose,
            source_observation_id=observation.observation_id,
            source_context_hash=observation.context_hash,
        )
        preview = self._plan_preview(action)
        elapsed_ms = (time.monotonic() - started) * 1000
        if not (
            preview.accepted
            and not preview.safety_violation
            and preview.details.get("collision_validation_claimed") is True
            and preview.details.get("point_count", 0) > 0
        ):
            return PolicyStepOutput(
                error_code="moveit_preview_rejected", confidence=0.0, inference_ms=elapsed_ms
            )
        return PolicyStepOutput(
            action=action,
            confidence=confidence,
            inference_ms=elapsed_ms,
            complete_after_action=True,
        )


class DualRateMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    fast_hz: float = 0.0
    slow_hz: float = 0.0
    switch_count: int = 0
    fast_steps: int = 0
    slow_plans: int = 0
    replans: int = 0
    timeouts: int = 0
    dispatched_steps: int = 0
    accepted_steps: int = 0
    policy_connected: bool | None = None


@dataclass(frozen=True)
class DualRateResult:
    reason: StopReason
    feedback: StepFeedback | None
    metrics: DualRateMetrics
    error: str | None = None


@dataclass
class _Rate:
    first: float = 0.0
    last: float = 0.0
    count: int = 0

    def sample(self, at_s: float) -> float:
        if not self.count:
            self.first = at_s
        self.last = at_s
        self.count += 1
        return (self.count - 1) / (self.last - self.first) if self.last > self.first else 0.0


def _submit[T](name: str, task: Callable[[], T]) -> Future[T]:
    future: Future[T] = Future()

    def work() -> None:
        try:
            future.set_result(task())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=work, name=name, daemon=True).start()
    return future


class DualRateController:
    """Schedule planning and policy inference while gating every action in the app."""

    def __init__(
        self,
        policy: FastPolicy,
        *,
        fast_hz: float = 20.0,
        slow_hz: float = 2.0,
        predict_timeout_s: float | None = None,
    ) -> None:
        if not 10.0 <= fast_hz <= 50.0 or not 0.2 <= slow_hz <= 2.0:
            raise ValueError("快环频率需在 10–50 Hz，慢环频率需在 0.2–2 Hz")
        self.policy = policy
        timeout = (
            policy.capabilities.predict_timeout_s
            if predict_timeout_s is None
            else predict_timeout_s
        )
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("预测超时时间必须是有限正数")
        self._predict_timeout_s = timeout
        self._fast_period_s = 1.0 / fast_hz
        self._slow_period_s = 1.0 / slow_hz
        self._run_lock = threading.Lock()
        self._metrics = DualRateMetrics()
        self._fast_work: Future[PolicyStepOutput] | None = None
        self._slow_work: Future[PolicyGoal | None] | None = None

    def _reserve_policy(self) -> bool:
        policy_id = id(self.policy)
        with _POLICY_RESERVATIONS_LOCK:
            if policy_id in _POLICY_RESERVATIONS:
                return False
            _POLICY_RESERVATIONS.add(policy_id)
            return True

    def _release_policy(self, _work: Future[PolicyStepOutput] | None = None) -> None:
        with _POLICY_RESERVATIONS_LOCK:
            _POLICY_RESERVATIONS.remove(id(self.policy))

    def _predict_busy(self) -> bool:
        return self._fast_work is not None and not self._fast_work.done()

    def metrics(self) -> DualRateMetrics:
        return self._metrics

    def _update(self, **changes: float | int | bool) -> None:
        self._metrics = self._metrics.model_copy(update=changes)

    def run(
        self,
        task_text: str,
        *,
        observe: Observe,
        dispatch: Dispatch,
        should_stop: ShouldStop,
        slow_plan: SlowPlan,
        max_steps: int = 100,
        initial_goal: PolicyGoal | None = None,
        authorize_goal: AuthorizeGoal | None = None,
    ) -> DualRateResult:
        if not task_text.strip() or max_steps < 1:
            raise ValueError("需提供任务文本与至少一个快环步数")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("双频控制器已有任务运行")
        self._metrics = DualRateMetrics()
        reserved = False
        try:
            if should_stop():
                return DualRateResult("stopped", None, self.metrics())
            reserved = self._reserve_policy()
            if not reserved:
                return DualRateResult("policy_busy", None, self.metrics(), "prediction_in_flight")
            if self._slow_work is not None and not self._slow_work.done():
                return DualRateResult("planner_error", None, self.metrics(), "slow_plan_in_flight")
            self._fast_work = self._slow_work = None
            self.policy.reset()
            return self._run(
                task_text,
                observe,
                dispatch,
                should_stop,
                slow_plan,
                max_steps,
                initial_goal,
                authorize_goal,
            )
        finally:
            try:
                if reserved:
                    pending = self._fast_work
                    if pending is not None and not pending.done():
                        # A timed-out thread may never return. Keep its policy
                        # reserved without running a second worker or reset.
                        pending.add_done_callback(self._release_policy)
                    else:
                        try:
                            self.policy.reset()
                        finally:
                            self._release_policy()
            finally:
                self._run_lock.release()

    def _run(
        self,
        task_text: str,
        observe: Observe,
        dispatch: Dispatch,
        should_stop: ShouldStop,
        slow_plan: SlowPlan,
        max_steps: int,
        goal: PolicyGoal | None,
        authorize_goal: AuthorizeGoal | None,
    ) -> DualRateResult:
        fast_rate, slow_rate = _Rate(), _Rate()
        next_fast = time.monotonic()
        next_slow = next_fast + self._slow_period_s if goal else next_fast
        pending_reason = "initial" if goal is None else None
        previous_recovery = -math.inf
        planning_deadline = 0.0
        chunk: deque[tuple[ActionPayload, ObservationPayload]] = deque()
        episode_id: str | None = None
        feedback: StepFeedback | None = None
        last_error: str | None = None
        reason: StopReason = "max_steps"
        deadline_in_flight = False
        while fast_rate.count < max_steps or deadline_in_flight:
            if should_stop():
                reason = "stopped"
                break
            now = time.monotonic()
            if self._slow_work is not None and self._slow_work.done():
                completed = self._slow_work
                self._slow_work = None
                if pending_reason is None:
                    if deadline_in_flight and self._predict_busy():
                        reason, last_error = "policy_busy", "prediction_in_flight"
                        break
                    deadline_in_flight = False
                    try:
                        updated_goal = completed.result()
                    except Exception as exc:
                        last_error = str(exc)
                        reason = "planner_error"
                        break
                    if updated_goal is None:
                        reason = "completed"
                        break
                    if updated_goal != goal:
                        self.policy.reset()
                        chunk.clear()
                        if goal is None:
                            next_fast = now
                        goal = updated_goal
                    if fast_rate.count >= max_steps:
                        break
            elif self._slow_work is not None and now >= planning_deadline:
                reason, last_error = "planner_error", "slow_plan_timeout"
                break

            replan_due = (
                pending_reason is not None and now - previous_recovery >= self._slow_period_s
            )
            if self._slow_work is None and (
                replan_due or (pending_reason is None and now >= next_slow)
            ):
                observation, world = observe()
                if observation.estop_engaged or should_stop():
                    reason = "stopped"
                    break
                request = PolicyRequest(
                    observation=observation, world_state=world, task_text=task_text, goal=goal
                )
                trigger = pending_reason or "periodic"
                if trigger not in ("initial", "periodic"):
                    previous_recovery = now
                    self._update(replans=self._metrics.replans + 1)
                self._update(
                    slow_hz=slow_rate.sample(now),
                    slow_plans=slow_rate.count,
                    switch_count=self._metrics.switch_count + 1 + int(goal is not None),
                )
                self._slow_work = _submit(
                    "bigsmall-slow-plan", partial(slow_plan, request, trigger)
                )
                pending_reason = None
                next_slow = now + self._slow_period_s
                planning_deadline = now + 60.0
            if goal is None or now < next_fast:
                time.sleep(min(_STOP_POLL_S, next_fast - now) if now < next_fast else _STOP_POLL_S)
                continue

            observation, world = observe()
            if observation.estop_engaged or should_stop():
                reason = "stopped"
                break
            if observation.episode_id != episode_id:
                chunk.clear()
                episode_id = observation.episode_id
            request = PolicyRequest(
                observation=observation, world_state=world, task_text=task_text, goal=goal
            )
            tick = time.monotonic()
            next_fast += self._fast_period_s
            if next_fast <= tick:
                next_fast = tick + self._fast_period_s
            self._update(fast_hz=fast_rate.sample(tick), fast_steps=fast_rate.count)
            if authorize_goal is not None:
                blocked = authorize_goal(goal, observation, world)
                if blocked is not None and not blocked.accepted:
                    feedback = blocked
                    if blocked.safety_violation or (
                        blocked.observation and blocked.observation.estop_engaged
                    ):
                        reason, last_error = "stopped", blocked.error_code
                        break
                    if blocked.details.get("recovery_allowed") is not True:
                        reason, last_error = "action_rejected", blocked.error_code
                        break
                    chunk.clear()
                    self.policy.reset()
                    pending_reason = last_error = "g3_rejected"
                    goal = None
                    continue
            if should_stop():
                reason = "stopped"
                break
            if chunk:
                next_action, source = chunk.popleft()
                output = PolicyStepOutput(action=next_action, source_observation=source)
            else:
                output_or_stop = self._predict(request, should_stop)
                if output_or_stop is None:
                    reason = "stopped"
                    break
                output = output_or_stop
            self._update(
                policy_connected=output.error_code
                not in ("timeout", "policy_unavailable", "policy_exception", "policy_closed")
            )
            if output.done:
                reason = "completed"
                break
            last_error = output.error_code
            if not last_error:
                source = output.source_observation or observation
                chunk.extend((action, source) for action in output.action_chunk)
                action = output.action if output.action is not None else chunk.popleft()[0]
                if (
                    source.episode_id != observation.episode_id
                    or source.clock_domain != observation.clock_domain
                ):
                    last_error = "invalid_policy_observation"
                elif action.kind == "action_chunk":
                    last_error = "nested_action_chunk"
                elif should_stop():
                    reason = "stopped"
                    break
                else:
                    feedback = dispatch(
                        action.model_copy(
                            update={
                                "source_observation_id": source.observation_id,
                                "source_context_hash": source.context_hash,
                                "command_seq": fast_rate.count,
                            }
                        ),
                        source,
                    )
                    self._update(
                        dispatched_steps=self._metrics.dispatched_steps + 1,
                        accepted_steps=self._metrics.accepted_steps + int(feedback.accepted),
                    )
                    if feedback.safety_violation or (
                        feedback.observation and feedback.observation.estop_engaged
                    ):
                        reason = "stopped"
                        break
                    if feedback.accepted:
                        if feedback.done or output.complete_after_action:
                            reason = "completed"
                            break
                        continue
                    if feedback.details.get("recovery_allowed") is not True:
                        reason, last_error = "action_rejected", feedback.error_code
                        break
                    last_error = "g3_rejected"
            if last_error == "timeout":
                self._update(timeouts=self._metrics.timeouts + 1)
                deadline_in_flight = self._predict_busy()
            chunk.clear()
            if not deadline_in_flight:
                self.policy.reset()
            pending_reason = last_error
            goal = None

        return DualRateResult(reason, feedback, self.metrics(), last_error)

    def _predict(self, request: PolicyRequest, should_stop: ShouldStop) -> PolicyStepOutput | None:
        deadline = time.monotonic() + self._predict_timeout_s
        pending = _submit("bigsmall-fast-policy", lambda: self.policy.predict(request))
        self._fast_work = pending
        while not should_stop():
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                return PolicyStepOutput(error_code="timeout", confidence=0.0)
            try:
                output = pending.result(timeout=min(_STOP_POLL_S, remaining_s))
                if time.monotonic() >= deadline:
                    return PolicyStepOutput(error_code="timeout", confidence=0.0)
                return output
            except FutureTimeout:
                if pending.done():
                    return PolicyStepOutput(error_code="timeout", confidence=0.0)
            except Exception:
                return PolicyStepOutput(error_code="policy_exception", confidence=0.0)
        return None
