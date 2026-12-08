"""Hybrid VLA skill backend: fast policy + BIGsmall G3/G4/SafetyShield."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from bigsmall_harness.core.recovery import CompletedActionLedger
from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import FastPolicy, PolicyGoal, PolicyRequest
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

VlaMode = Literal["raw_vla_openloop", "hybrid_vla_bigsmall"]


@dataclass(frozen=True)
class VLAHybridResult:
    mode: VlaMode
    accepted_actions: tuple[ActionPayload, ...]
    g3: str
    g4: str
    shield: str
    reasons: tuple[str, ...] = ()
    confidence: float = 1.0


@dataclass
class _Ledger:
    committed_steps: int = 0
    committed_skills: list[str] = field(default_factory=list)


class VLASkillBackend:
    """Wrap an arbitrary FastPolicy with non-pausing guardrails.

    The backend is a policy adapter, not an environment adapter: it never reads
    simulator qpos/qvel/xpos or object-ID contact state.
    """

    def __init__(
        self,
        policy: FastPolicy,
        *,
        mode: VlaMode = "hybrid_vla_bigsmall",
        max_chunk: int = 8,
        confidence_threshold: float = 0.35,
        observation_ttl_s: float = 0.75,
        workspace_min: tuple[float, float, float] = (-0.65, -0.65, 0.02),
        workspace_max: tuple[float, float, float] = (0.85, 0.65, 1.25),
        max_delta_m: float = 0.08,
    ) -> None:
        if max_chunk < 1 or max_chunk > 256:
            raise ValueError("max_chunk 必须在 [1, 256]")
        self.policy = policy
        self.mode = mode
        self.max_chunk = max_chunk
        self.confidence_threshold = confidence_threshold
        self.observation_ttl_s = observation_ttl_s
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.max_delta_m = max_delta_m
        self._ledger = _Ledger()
        self._action_ledger = CompletedActionLedger()

    @property
    def committed_steps(self) -> int:
        return self._ledger.committed_steps

    def reset(self) -> None:
        self._ledger = _Ledger()
        self._action_ledger = CompletedActionLedger()
        self.policy.reset()

    def _in_workspace(self, action: ActionPayload) -> bool:
        if action.kind != "eef_pose" or action.target_pose is None:
            return True
        point = action.target_pose
        return all(
            low - 1e-9 <= float(value) <= high + 1e-9
            for value, low, high in zip(point, self.workspace_min, self.workspace_max, strict=True)
        )

    def evaluate(
        self,
        *,
        observation: ObservationPayload,
        world_state: WorldState,
        task_text: str,
        goal: PolicyGoal | None = None,
    ) -> VLAHybridResult:
        if observation.estop_engaged or observation.sensor_status != "VALID":
            return VLAHybridResult(
                self.mode, (), "REJECT", "BLOCKED", "BLOCKED", ("estop_or_invalid",)
            )
        if world_state.observation_id != observation.observation_id:
            return VLAHybridResult(
                self.mode, (), "REJECT", "BLOCKED", "ALLOW", ("stale_world_state",)
            )
        request = PolicyRequest(
            observation=observation,
            world_state=world_state,
            task_text=task_text,
            goal=goal,
        )
        output = self.policy.predict(request)
        if output.error_code:
            return VLAHybridResult(
                self.mode, (), "REJECT", "BLOCKED", "ALLOW", (output.error_code,), output.confidence
            )
        raw = (output.action,) if output.action is not None else output.action_chunk
        actions = tuple(action for action in raw if action is not None)
        if self.mode == "raw_vla_openloop":
            return VLAHybridResult(self.mode, actions, "BYPASSED", "BYPASSED", "BYPASSED")
        if not actions:
            return VLAHybridResult(self.mode, (), "REJECT", "BLOCKED", "ALLOW", ("empty_chunk",))
        if len(actions) > self.max_chunk:
            actions = actions[: self.max_chunk]
        if output.confidence < self.confidence_threshold:
            return VLAHybridResult(
                self.mode, (), "REJECT", "BLOCKED", "ALLOW", ("low_confidence",), output.confidence
            )
        source_id = output.source_observation.observation_id if output.source_observation else None
        if source_id is not None and source_id != observation.observation_id:
            return VLAHybridResult(
                self.mode, (), "DEFER", "BLOCKED", "ALLOW", ("stale_policy_observation",)
            )
        accepted: list[ActionPayload] = []
        reasons: list[str] = []
        for action in actions:
            if action.kind not in ("directional_delta", "eef_pose", "hold", "stop"):
                reasons.append("unsupported_fast_action")
                continue
            if action.kind == "directional_delta" and action.delta_pose is not None:
                norm = math.sqrt(sum(float(value) ** 2 for value in action.delta_pose))
                if norm > self.max_delta_m:
                    reasons.append("delta_out_of_bounds")
                    continue
            if not self._in_workspace(action):
                reasons.append("workspace_violation")
                continue
            accepted.append(
                action.model_copy(
                    update={
                        "source_observation_id": observation.observation_id,
                        "source_context_hash": observation.context_hash,
                    }
                )
            )
        if not accepted:
            return VLAHybridResult(
                self.mode, (), "REJECT", "BLOCKED", "BLOCKED", tuple(reasons), output.confidence
            )
        self._ledger.committed_steps += len(accepted)
        self._ledger.committed_skills.extend(
            str(action.skill_name or action.kind) for action in accepted
        )
        return VLAHybridResult(
            self.mode,
            tuple(accepted),
            "ACCEPT",
            "COMMITTED",
            "ALLOW",
            tuple(reasons),
            output.confidence,
        )
