"""G4 Effect-Dependency DAG planner & irreversible action ledger."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from graphlib import TopologicalSorter
from typing import Any, Literal


@dataclass(frozen=True)
class ActionNode:
    step_id: str
    skill: str
    irreversible: bool
    preconditions: tuple[str, ...]
    effects: tuple[str, ...]
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class _Commit:
    node: ActionNode
    verified_at_sim_s: float
    evidence_hash: str


class CompletedActionLedger:
    """Tracks physically verified commits and prevents resubmitting irreversible steps."""

    def __init__(self) -> None:
        self._commits: dict[str, _Commit] = {}
        self._preserved: tuple[str, ...] = ()
        self._resubmissions: list[dict[str, Any]] = []

    @property
    def completed_resubmissions(self) -> int:
        return len(self._resubmissions)

    def record_committed(
        self, node: ActionNode, verified_at_sim_s: float, evidence_hash: str
    ) -> None:
        if not math.isfinite(verified_at_sim_s) or verified_at_sim_s < 0:
            raise ValueError("commit requires a valid simulation timestamp")
        if not evidence_hash.strip() or not node.effects:
            raise ValueError("commit requires postconditions and verifier evidence")
        prior = self._commits.get(node.step_id)
        if prior and (prior.node != node or verified_at_sim_s < prior.verified_at_sim_s):
            raise ValueError("inconsistent commit identity or timestamp")
        self._commits[node.step_id] = _Commit(node, verified_at_sim_s, evidence_hash)

    def audit_dispatch(self, step_id: str, active_effects: Mapping[str, bool]) -> bool:
        commit = self._commits.get(step_id)
        if commit is None or not commit.node.irreversible:
            return True
        states = [active_effects.get(effect) for effect in commit.node.effects]
        if all(state is True for state in states):
            self._resubmissions.append(
                {
                    "step_id": step_id,
                    "active_effects": dict.fromkeys(commit.node.effects, True),
                    "commit_evidence_hash": commit.evidence_hash,
                    "verified_at_sim_s": commit.verified_at_sim_s,
                }
            )
            return False
        return any(state is False for state in states)

    def is_committed(self, node: ActionNode) -> bool:
        commit = self._commits.get(node.step_id)
        if commit is not None and commit.node != node:
            raise ValueError("task node differs from committed action")
        return commit is not None

    def set_preserved(self, step_ids: Iterable[str]) -> None:
        self._preserved = tuple(step_ids)

    def summary(self) -> dict[str, Any]:
        return {
            "committed_steps": {k: asdict(v) for k, v in self._commits.items()},
            "preserved_steps": list(self._preserved),
            "resubmission_events": deepcopy(self._resubmissions),
            "completed_resubmissions": self.completed_resubmissions,
        }


@dataclass(frozen=True)
class RecoveryPlan:
    mode: Literal["LOCAL_BOUNDED", "ESCALATE_CLOUD", "SAFE_STOP"]
    steps_to_run: tuple[str, ...]
    preserved_steps: tuple[str, ...]
    affected_step_ids: tuple[str, ...]


class EffectDependencyPlanner:
    def __init__(
        self,
        nodes: Iterable[ActionNode],
        local_skills: Iterable[str],
        max_local_retries: int = 2,
    ) -> None:
        by_id: dict[str, ActionNode] = {}
        for node in nodes:
            if not node.step_id or node.step_id in by_id:
                raise ValueError("empty or duplicate step ID")
            by_id[node.step_id] = node
        deps = {key: node.depends_on for key, node in by_id.items()}
        if any(p not in by_id for parents in deps.values() for p in parents):
            raise ValueError("dependency references unknown step")
        self._order = tuple(by_id[k] for k in TopologicalSorter(deps).static_order())
        self._skills = frozenset(local_skills)
        if type(max_local_retries) is not int or max_local_retries < 0:
            raise ValueError("invalid local retry limit")
        self._limit = max_local_retries

    def plan(
        self,
        ledger: CompletedActionLedger,
        broken_effects: Iterable[str],
        *,
        retries_used: int,
        now_sim_s: float,
        recovery_deadline_sim_s: float,
        safety_violation: bool = False,
    ) -> RecoveryPlan:
        broken = set(broken_effects)
        affected: set[str] = set()
        for node in self._order:
            direct = bool(broken & set(node.effects)) or bool(broken & set(node.preconditions))
            downstream = any(dep in affected for dep in node.depends_on)
            if direct or downstream or not ledger.is_committed(node):
                if direct or downstream:
                    affected.add(node.step_id)
        preserved = tuple(
            n.step_id for n in self._order if ledger.is_committed(n) and n.step_id not in affected
        )
        ledger.set_preserved(preserved)
        to_run = tuple(n.step_id for n in self._order if n.step_id in affected)

        if safety_violation:
            return RecoveryPlan("SAFE_STOP", (), preserved, to_run)
        if not to_run:
            return RecoveryPlan("LOCAL_BOUNDED", (), preserved, ())
        if retries_used >= self._limit or now_sim_s >= recovery_deadline_sim_s:
            return RecoveryPlan("ESCALATE_CLOUD", to_run, preserved, to_run)
        if any(
            (n.skill not in self._skills) or (n.irreversible and ledger.is_committed(n))
            for n in self._order
            if n.step_id in affected
        ):
            return RecoveryPlan("ESCALATE_CLOUD", to_run, preserved, to_run)
        return RecoveryPlan("LOCAL_BOUNDED", to_run, preserved, to_run)
