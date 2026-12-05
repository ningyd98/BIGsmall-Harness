"""按序持久化应用会话事件，并为 Studio 提供并发订阅。"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from threading import Condition
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class StudioEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    sequence: int = Field(ge=0)
    type: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    mission_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class EventBus:
    def __init__(self, root: Path) -> None:
        self.session_id = uuid4().hex
        self.session_dir = root / self.session_id
        self.events_path = self.session_dir / "events.jsonl"
        self._condition = Condition()
        self._sequence = 0
        self._recent: deque[StudioEvent] = deque(maxlen=2048)

    @property
    def sequence(self) -> int:
        with self._condition:
            return self._sequence

    def publish(
        self, event_type: str, payload: dict[str, Any], *, mission_id: str | None = None
    ) -> StudioEvent:
        with self._condition:
            event = StudioEvent(
                session_id=self.session_id,
                sequence=self._sequence + 1,
                type=event_type,
                mission_id=mission_id,
                payload=payload,
            )
            self.session_dir.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as log:
                log.write(event.model_dump_json() + "\n")
            self._recent.append(event)
            self._sequence = event.sequence
            self._condition.notify_all()
            return event

    def since(self, sequence: int, timeout_s: float = 0.0) -> tuple[StudioEvent, ...]:
        with self._condition:
            self._condition.wait_for(lambda: self._sequence > sequence, timeout_s)
            return tuple(event for event in self._recent if event.sequence > sequence)

    async def async_since(self, sequence: int, timeout_s: float = 0.5) -> tuple[StudioEvent, ...]:
        return await asyncio.to_thread(self.since, sequence, timeout_s)


def read_session_events(path: Path) -> tuple[StudioEvent, ...]:
    with path.open(encoding="utf-8") as stream:
        return tuple(StudioEvent.model_validate_json(line) for line in stream if line.strip())
