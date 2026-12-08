"""双臂并行执行器：字典序锁、租约、维护型不变量与安全检查点。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock


class BimanualLockError(RuntimeError):
    pass


@dataclass
class LexicographicLock:
    """共享资源（如中央篮口）按字典序获取，带租约防死锁。"""

    lease_s: float = 2.0
    _locks: dict[str, Lock] = field(default_factory=dict)
    _guard: Lock = field(default_factory=Lock)
    _holders: dict[str, tuple[str, float]] = field(default_factory=dict)
    waits: int = 0

    def _lock_for(self, key: str) -> Lock:
        with self._guard:
            return self._locks.setdefault(key, Lock())

    def acquire(self, keys: Iterable[str], *, owner: str) -> tuple[str, ...]:
        ordered = tuple(sorted(set(keys)))
        acquired: list[str] = []
        deadline = time.monotonic() + self.lease_s
        for key in ordered:
            lock = self._lock_for(key)
            remaining = max(0.0, deadline - time.monotonic())
            if not lock.acquire(timeout=remaining):
                for held in reversed(acquired):
                    self._lock_for(held).release()
                raise BimanualLockError(f"lock timeout for {key}")
            acquired.append(key)
            with self._guard:
                self._holders[key] = (owner, time.monotonic() + self.lease_s)
        self.waits += 1
        return tuple(acquired)

    def release(self, keys: Iterable[str]) -> None:
        for key in sorted(set(keys), reverse=True):
            lock = self._lock_for(key)
            with self._guard:
                self._holders.pop(key, None)
            if lock.locked():
                lock.release()

    @contextmanager
    def hold(self, keys: Iterable[str], *, owner: str) -> Iterator[tuple[str, ...]]:
        acquired = self.acquire(keys, owner=owner)
        try:
            yield acquired
        finally:
            self.release(acquired)

    def expired(self) -> tuple[str, ...]:
        now = time.monotonic()
        with self._guard:
            return tuple(key for key, (_, expires) in self._holders.items() if expires < now)


@dataclass
class MaintenanceInvariant:
    """持续维护型不变量：例如左臂扶稳容器期间不得松手。"""

    arm: str
    object_id: str
    description: str
    violations: int = 0
    _active: bool = False

    def start(self) -> None:
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def check(self, holding: dict[str, str | None]) -> bool:
        if not self._active:
            return True
        ok = holding.get(self.arm) == self.object_id
        if not ok:
            self.violations += 1
        return ok

    def release(self) -> None:
        self._active = False


@dataclass(frozen=True)
class BranchResult:
    arm: str
    ok: bool
    detail: str


class BimanualExecutor:
    """把双臂动作串成可检查点的并行分支；实际物理步进由仿真运行时完成。"""

    def __init__(self, *, lease_s: float = 2.0) -> None:
        self.locks = LexicographicLock(lease_s=lease_s)
        self.maintenance: dict[str, MaintenanceInvariant] = {}
        self.aborted = False
        self.branch_count = 0
        self.last_abort_reason = ""

    def register_maintenance(self, invariant: MaintenanceInvariant) -> None:
        self.maintenance[invariant.arm] = invariant
        invariant.start()

    def check_invariants(self, holding: dict[str, str | None]) -> bool:
        return all(invariant.check(holding) for invariant in self.maintenance.values())

    def run_branches(
        self,
        branches: dict[str, Callable[[], BranchResult]],
        *,
        checkpoint: Callable[[], None] | None = None,
    ) -> dict[str, BranchResult]:
        """确定性交错执行分支；任一分支失败时保留其它分支已产生的结果。"""
        results: dict[str, BranchResult] = {}
        for arm in sorted(branches):
            if checkpoint is not None:
                checkpoint()
            if self.aborted:
                results[arm] = BranchResult(arm, False, "preempted")
                continue
            result = branches[arm]()
            results[arm] = result
            self.branch_count += 1
            if not result.ok:
                self.aborted = True
        return results

    def abort(self, reason: str) -> None:
        self.aborted = True
        self.last_abort_reason = reason
