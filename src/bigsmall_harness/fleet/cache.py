"""Zero-GT semantic plan cache keyed by scene signature + normalized intent."""

from __future__ import annotations

import hashlib
import re
import time


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class SemanticPlanCache:
    def __init__(self, *, ttl_s: float = 900.0) -> None:
        self.ttl_s = max(1.0, ttl_s)
        self._entries: dict[str, tuple[str, float]] = {}
        self.hits = 0
        self.misses = 0

    def key(self, *, scene_signature: str, instruction: str) -> str:
        raw = f"{scene_signature}|{_normalize(instruction)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self, *, scene_signature: str, instruction: str, now: float | None = None
    ) -> str | None:
        key = self.key(scene_signature=scene_signature, instruction=instruction)
        stamp = time.monotonic() if now is None else now
        value = self._entries.get(key)
        if value is None:
            self.misses += 1
            return None
        plan, created = value
        if stamp - created > self.ttl_s:
            self._entries.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return plan

    def put(
        self,
        *,
        scene_signature: str,
        instruction: str,
        plan: str,
        now: float | None = None,
    ) -> None:
        key = self.key(scene_signature=scene_signature, instruction=instruction)
        self._entries[key] = (plan, time.monotonic() if now is None else now)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
