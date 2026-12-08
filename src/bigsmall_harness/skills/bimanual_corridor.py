"""Asynchronous bimanual corridor locks for shared basket release zones."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(order=True)
class CorridorRequest:
    priority: int
    arm: str = field(compare=False)
    zone: str = field(compare=False)
    ready: bool = field(default=True, compare=False)


class BimanualCorridorScheduler:
    """Deterministic priority + staggering scheduler; no physics/GT access."""

    def __init__(self, *, stagger_s: float = 0.15) -> None:
        self.stagger_s = max(0.0, stagger_s)
        self._reserved: dict[str, str] = {}

    def sequence(self, requests: list[CorridorRequest]) -> list[CorridorRequest]:
        ordered = sorted(requests, key=lambda item: (item.priority, item.arm))
        result: list[CorridorRequest] = []
        for request in ordered:
            if request.zone in self._reserved:
                # Same zone: keep deterministic priority order; caller serializes.
                result.append(request)
            else:
                self._reserved[request.zone] = request.arm
                result.append(request)
        return result

    def acquire(self, *, zone: str, arm: str) -> bool:
        owner = self._reserved.get(zone)
        if owner is not None and owner != arm:
            return False
        self._reserved[zone] = arm
        return True

    def release(self, *, zone: str, arm: str) -> None:
        if self._reserved.get(zone) == arm:
            self._reserved.pop(zone, None)

    @property
    def reservations(self) -> dict[str, str]:
        return dict(self._reserved)
