"""Latest online observation shared between capture and perception."""

from __future__ import annotations

from threading import Lock

from bigsmall_harness.schemas import ObservationPayload


class SensorBus:
    def __init__(self) -> None:
        self._lock = Lock()
        self._observation: ObservationPayload | None = None

    def publish(self, observation: ObservationPayload) -> None:
        with self._lock:
            self._observation = observation

    def latest(self) -> ObservationPayload | None:
        with self._lock:
            return self._observation
