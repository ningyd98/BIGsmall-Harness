"""Priority scheduling for up to 10 robots sharing one edge GPU and cloud quota."""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotSlot:
    robot_id: str
    tier: str = "local"
    vram_gb: float = 6.0
    available: bool = True


@dataclass(frozen=True)
class FleetTask:
    task_id: str
    robot_id: str
    urgency: float
    complexity: float
    estimated_duration_s: float
    risk: str = "normal"
    plan_signature: str = ""


@dataclass(frozen=True)
class ScheduledTask:
    task_id: str
    robot_id: str
    tier: str
    reason: str
    waited_s: float = 0.0


class FleetScheduler:
    """Dynamic urgency > recovery > normal; deterministic tie-break by task_id."""

    def __init__(
        self,
        slots: list[RobotSlot],
        *,
        edge_vram_budget_gb: float = 16.0,
        cloud_concurrency: int = 2,
    ) -> None:
        self.slots = {slot.robot_id: slot for slot in slots}
        self.edge_vram_budget_gb = edge_vram_budget_gb
        self.cloud_concurrency = max(1, cloud_concurrency)
        self._queue: list[tuple[float, int, str, FleetTask]] = []
        self._counter = itertools.count()
        self._queued_at: dict[str, float] = {}

    def enqueue(self, task: FleetTask, *, now: float | None = None) -> None:
        stamp = time.monotonic() if now is None else now
        if task.task_id not in self._queued_at:
            self._queued_at[task.task_id] = stamp
        priority = -(
            task.urgency * 2.0 + (0.5 if task.risk == "recovery" else 0.0) + task.complexity
        )
        heapq.heappush(self._queue, (priority, next(self._counter), task.task_id, task))

    def _vram_used(self, active: list[ScheduledTask]) -> float:
        return sum(self.slots[item.robot_id].vram_gb for item in active if item.tier == "local")

    def schedule(
        self,
        *,
        active: list[ScheduledTask] | None = None,
        cloud_active: int = 0,
        now: float | None = None,
    ) -> list[ScheduledTask]:
        active = list(active or [])
        stamp = time.monotonic() if now is None else now
        result: list[ScheduledTask] = []
        while self._queue:
            _, _, task_id, task = heapq.heappop(self._queue)
            slot = self.slots.get(task.robot_id)
            if slot is None or not slot.available:
                continue
            waited = max(0.0, stamp - self._queued_at.get(task_id, stamp))
            tier = "cloud" if task.complexity >= 0.55 else "local"
            if (
                tier == "cloud"
                and cloud_active + sum(1 for item in result if item.tier == "cloud")
                >= self.cloud_concurrency
            ):
                tier = "local"
                reason = "cloud_concurrency_limited"
            elif tier == "local" and (
                self._vram_used(active + result) + slot.vram_gb > self.edge_vram_budget_gb
            ):
                tier = "cloud"
                reason = "edge_vram_limited"
            else:
                reason = "urgency" if task.risk == "recovery" else "norms"
            result.append(
                ScheduledTask(
                    task_id=task.task_id,
                    robot_id=task.robot_id,
                    tier=tier,
                    reason=reason,
                    waited_s=round(waited, 6),
                )
            )
            self._queued_at.pop(task_id, None)
        return result
