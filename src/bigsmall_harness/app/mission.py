"""单工作线程任务队列、抢占及操作员状态机。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Condition, Event, Thread, current_thread
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from bigsmall_harness.app.events import EventBus

MissionStatus = Literal[
    "PENDING", "RUNNING", "PAUSED", "WAITING_HITL", "SUCCEEDED", "FAILED", "CANCELLED", "ESTOPPED"
]
_FINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "ESTOPPED"})


class MissionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mission_id: str
    instruction: str
    status: MissionStatus = "PENDING"
    submitted_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    detail: str = ""
    skill_name: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    steps: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class MissionResult:
    ok: bool
    detail: str = ""
    steps: tuple[dict[str, Any], ...] = ()


class MissionInterrupted(RuntimeError):
    """任务已取消或进入急停状态。"""


class MissionControl:
    def __init__(self, manager: MissionManager, mission_id: str, cancelled: Event) -> None:
        self._manager = manager
        self.mission_id = mission_id
        self.cancelled = cancelled

    def checkpoint(self, *, wait: bool = True) -> bool:
        return self._manager.checkpoint(self.mission_id, wait=wait)

    def waiting_hitl(self, waiting: bool) -> None:
        self._manager.mark_waiting_hitl(self.mission_id, waiting)

    def cancel(self, reason: str) -> None:
        self._manager.cancel(self.mission_id, reason=reason)

    def estop(self, reason: str) -> None:
        self._manager.estop(reason)


class MissionManager:
    def __init__(
        self, events: EventBus, runner: Callable[[MissionRecord, MissionControl], MissionResult]
    ) -> None:
        self._events = events
        self._runner = runner
        self._cv = Condition()
        self._queue: deque[str] = deque()
        self._records: dict[str, MissionRecord] = {}
        self._cancelled: dict[str, Event] = {}
        self._active: str | None = None
        self._awaiting_hitl: str | None = None
        self._manual = False
        self._estop_active = False
        self._stopping = False
        self._worker: Thread | None = None

    @property
    def estop_active(self) -> bool:
        with self._cv:
            return self._estop_active

    def start(self) -> None:
        with self._cv:
            if self._worker is None or not self._worker.is_alive():
                self._stopping = False
                self._worker = Thread(target=self._work, name="bigsmall-missions", daemon=True)
                self._worker.start()

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            for mission_id, record in self._records.items():
                if record.status not in _FINAL:
                    self._interrupt(mission_id, "CANCELLED", "应用停止")
            self._queue.clear()
            worker = self._worker
            self._cv.notify_all()
        if worker is not None and worker is not current_thread():
            worker.join(timeout=5)
            if worker.is_alive():
                raise TimeoutError("任务线程未在停止时限内退出")

    def records(self) -> tuple[MissionRecord, ...]:
        with self._cv:
            return tuple(self._records.values())

    def get(self, mission_id: str) -> MissionRecord:
        with self._cv:
            return self._records[mission_id]

    def wait(self, mission_id: str, timeout_s: float | None = None) -> MissionRecord:
        with self._cv:
            if not self._cv.wait_for(lambda: self._records[mission_id].status in _FINAL, timeout_s):
                raise TimeoutError("等待任务结束超时")
            return self._records[mission_id]

    def submit(
        self,
        instruction: str,
        *,
        preempt: bool = False,
        skill_name: str | None = None,
        inputs: dict[str, Any] | None = None,
    ) -> MissionRecord:
        if not instruction.strip():
            raise ValueError("请输入任务指令")
        with self._cv:
            if self._estop_active:
                raise RuntimeError("急停锁定中")
            if self._worker is None or not self._worker.is_alive() or self._stopping:
                raise RuntimeError("应用任务服务未运行")
            if preempt and self._active is not None:
                self.cancel(self._active, reason="新任务抢占")
            record = MissionRecord(
                mission_id=uuid4().hex,
                instruction=instruction.strip(),
                skill_name=skill_name,
                inputs=inputs or {},
            )
            self._records[record.mission_id] = record
            self._cancelled[record.mission_id] = Event()
            (self._queue.appendleft if preempt else self._queue.append)(record.mission_id)
            self._publish(record)
            self._cv.notify_all()
            return record

    def _publish(self, record: MissionRecord) -> None:
        self._events.publish(
            "mission_status", record.model_dump(mode="json"), mission_id=record.mission_id
        )

    def _update(
        self,
        mission_id: str,
        status: MissionStatus,
        detail: str = "",
        *,
        steps: tuple[dict[str, Any], ...] | None = None,
    ) -> MissionRecord:
        update: dict[str, Any] = {
            "status": status,
            "detail": detail,
            "updated_at_utc": datetime.now(UTC),
        }
        if steps is not None:
            update["steps"] = steps
        record = self._records[mission_id].model_copy(update=update)
        self._records[mission_id] = record
        self._publish(record)
        self._cv.notify_all()
        return record

    def pause(self, mission_id: str) -> MissionRecord:
        with self._cv:
            record = self._records[mission_id]
            if record.status in _FINAL:
                raise RuntimeError("已结束的任务不能暂停")
            return self._update(mission_id, "PAUSED")

    def resume(self, mission_id: str) -> MissionRecord:
        with self._cv:
            if self._records[mission_id].status != "PAUSED":
                raise RuntimeError("只有暂停的任务才能恢复")
            status: MissionStatus = "PENDING"
            if self._active == mission_id:
                status = "WAITING_HITL" if self._awaiting_hitl == mission_id else "RUNNING"
            return self._update(mission_id, status)

    def _interrupt(self, mission_id: str, status: MissionStatus, detail: str) -> MissionRecord:
        self._cancelled[mission_id].set()
        return self._update(mission_id, status, detail)

    def cancel(self, mission_id: str, *, reason: str = "操作者取消") -> MissionRecord:
        with self._cv:
            record = self._records[mission_id]
            if record.status in _FINAL:
                return record
            if mission_id in self._queue:
                self._queue.remove(mission_id)
            return self._interrupt(mission_id, "CANCELLED", reason)

    def preempt(self, instruction: str) -> MissionRecord:
        return self.submit(instruction, preempt=True)

    def estop(self, reason: str) -> None:
        with self._cv:
            self._estop_active = True
            for mission_id, record in self._records.items():
                if record.status not in _FINAL:
                    self._interrupt(mission_id, "ESTOPPED", reason)
            self._queue.clear()
            self._cv.notify_all()

    def reset_estop(self) -> None:
        with self._cv:
            if not self._cv.wait_for(lambda: self._active is None and not self._manual, 3):
                raise RuntimeError("正在等待中断的动作停止")
            self._estop_active = False
            self._cv.notify_all()

    @contextmanager
    def manual_operation(
        self, *, operation: str = "点动", require_idle_queue: bool = False
    ) -> Iterator[None]:
        with self._cv:
            if self._active is not None or self._manual or (require_idle_queue and self._queue):
                raise RuntimeError(f"当前有任务或手动操作，无法{operation}")
            self._manual = True
        try:
            yield
        finally:
            with self._cv:
                self._manual = False
                self._cv.notify_all()

    def checkpoint(self, mission_id: str, *, wait: bool = True) -> bool:
        with self._cv:
            if wait:
                self._cv.wait_for(lambda: self._records[mission_id].status != "PAUSED")
            if self._cancelled[mission_id].is_set():
                raise MissionInterrupted(self._records[mission_id].detail)
            return self._records[mission_id].status != "PAUSED"

    def mark_waiting_hitl(self, mission_id: str, waiting: bool) -> None:
        with self._cv:
            self._awaiting_hitl = mission_id if waiting else None
            record = self._records[mission_id]
            if record.status not in _FINAL and record.status != "PAUSED":
                self._update(mission_id, "WAITING_HITL" if waiting else "RUNNING")

    def _next_ready(self) -> str | None:
        if self._estop_active or self._manual:
            return None
        return next((key for key in self._queue if self._records[key].status == "PENDING"), None)

    def _work(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._stopping or self._next_ready() is not None)
                if self._stopping:
                    return
                mission_id = self._next_ready()
                assert mission_id is not None
                self._queue.remove(mission_id)
                self._active = mission_id
                record = self._update(mission_id, "RUNNING")
                control = MissionControl(self, mission_id, self._cancelled[mission_id])
            try:
                result = self._runner(record, control)
            except Exception as exc:
                result = MissionResult(False, str(exc))
            with self._cv:
                self._active = None
                self._awaiting_hitl = None
                if self._records[mission_id].status not in _FINAL:
                    self._update(
                        mission_id,
                        "SUCCEEDED" if result.ok else "FAILED",
                        result.detail,
                        steps=result.steps,
                    )
                self._cv.notify_all()
