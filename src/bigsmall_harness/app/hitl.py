"""人工审批队列。超时、取消和急停均保持动作未下发。"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from threading import Condition
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bigsmall_harness.app.events import EventBus
from bigsmall_harness.app.mission import MissionControl, MissionInterrupted
from bigsmall_harness.schemas import ActionPayload


class HitlDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    decision: Literal["approve", "reject", "modify", "cancel_mission"]
    operator_id: str = Field(default="工作站操作者", min_length=1)
    modified_action: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_modification(self) -> HitlDecision:
        if (self.decision == "modify") != (self.modified_action is not None):
            raise ValueError("修改动作时必须提供动作内容")
        return self


class HitlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    mission_id: str
    reason: str
    action: ActionPayload
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class HitlGate:
    def __init__(self, events: EventBus, *, timeout_s: float = 30) -> None:
        self._events = events
        self._timeout_s = timeout_s
        self._cv = Condition()
        self._requests: dict[str, HitlRequest] = {}
        self._decisions: dict[str, HitlDecision] = {}

    def pending(self) -> tuple[HitlRequest, ...]:
        with self._cv:
            return tuple(req for key, req in self._requests.items() if key not in self._decisions)

    def wake(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def request(self, control: MissionControl, action: ActionPayload, reason: str) -> HitlDecision:
        request = HitlRequest(
            request_id=uuid4().hex, mission_id=control.mission_id, reason=reason, action=action
        )
        control.waiting_hitl(True)
        try:
            deadline = time.monotonic() + self._timeout_s
            with self._cv:
                self._requests[request.request_id] = request
                self._events.publish(
                    "hitl_requested", request.model_dump(mode="json"), mission_id=control.mission_id
                )
                while True:
                    if control.cancelled.is_set():
                        self._events.publish(
                            "hitl_interrupted",
                            {"request_id": request.request_id},
                            mission_id=control.mission_id,
                        )
                        raise MissionInterrupted("人工审批已中断")
                    if request.request_id in self._decisions:
                        return self._decisions[request.request_id]
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._events.publish(
                            "hitl_timeout",
                            {"request_id": request.request_id},
                            mission_id=control.mission_id,
                        )
                        raise TimeoutError("人工审批超时")
                    self._cv.wait(min(remaining, 0.1))
        finally:
            with self._cv:
                self._requests.pop(request.request_id, None)
                self._decisions.pop(request.request_id, None)
            control.waiting_hitl(False)

    def resolve(self, request_id: str, decision: HitlDecision) -> HitlRequest:
        with self._cv:
            request = self._requests[request_id]
            if request_id in self._decisions:
                raise RuntimeError("该审批已处理")
            if decision.modified_action is not None:
                ActionPayload.model_validate(
                    {**request.action.model_dump(), **decision.modified_action}
                )
            self._events.publish(
                "hitl_resolved",
                {"request_id": request_id, **decision.model_dump(mode="json")},
                mission_id=request.mission_id,
            )
            self._decisions[request_id] = decision
            self._cv.notify_all()
            return request
