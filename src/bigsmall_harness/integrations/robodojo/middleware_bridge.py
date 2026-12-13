"""Episode-local protection and memory for XPolicyLab's public RGB and 16D EE stream."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from bigsmall_harness.core.recovery import (
    ActionNode,
    CompletedActionLedger,
    EffectDependencyPlanner,
)
from bigsmall_harness.core.safety import SafetyLimits, WorkspaceBounds
from bigsmall_harness.middleware.base import ActionContext, MiddlewareDecision
from bigsmall_harness.middleware.consistency_gate import ConsistencyGateMiddleware
from bigsmall_harness.middleware.safety_shield import (
    Capsule,
    SafetyShieldMiddleware,
    preflight_dual_arm,
)
from bigsmall_harness.runtime.context_engine import ContextEngine, TurnRecord
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

_LOWER = np.array([-0.55, -0.45, 0.745])
_UPPER = np.array([0.55, 0.45, 1.25])
_STEP_M = 0.025
_TIP_RADIUS_M = 0.005
_MIN_GAP_M = 0.05
_MIN_CENTER_M = _MIN_GAP_M + 2 * _TIP_RADIUS_M
_POSITIONS = (slice(0, 3), slice(8, 11))
_EFFECT_ACTIONS = {"APPROACH_AND_GRASP", "MOVE_AND_PLACE", "PUSH_OR_SLIDE"}
_HISTORY_TOKEN_BUDGET = 16000  # Leaves room for current images, instruction and completion.


def visual_changed(before: np.ndarray, after: np.ndarray) -> bool:
    """Use a sparse RGB sample. Ignore sub-LSB noise but retain localized motion."""
    if before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError("expected two equal-sized HWC RGB frames")
    delta = np.abs(after[::4, ::4].astype(np.int16) - before[::4, ::4].astype(np.int16))
    return float(np.mean(delta.max(axis=2) > 12)) >= 0.001


def _xyz(position: np.ndarray) -> tuple[float, float, float]:
    return float(position[0]), float(position[1]), float(position[2])


def _capsule(position: np.ndarray) -> tuple[Capsule, ...]:
    # The observed link6 tip is a sphere (a degenerate capsule); no other links are observed.
    point = _xyz(position)
    return (Capsule(point, point, radius_m=_TIP_RADIUS_M),)


def _outside(state: np.ndarray) -> bool:
    return any(np.any((state[pos] < _LOWER) | (state[pos] > _UPPER)) for pos in _POSITIONS)


def _reentry_step(prev: np.ndarray) -> np.ndarray:
    """Move only towards an in-box hold, with a shared fraction for both tips."""
    current = np.stack([prev[pos] for pos in _POSITIONS])
    goal = np.clip(current, _LOWER, _UPPER)
    axis = goal[1] - goal[0]
    length = math.hypot(*axis)
    if length < _MIN_CENTER_M:
        observed = current[1] - current[0]
        distance = math.hypot(*observed)
        # Projection can remove an entire separation axis. If rotating onto
        # the projected line would cut through the clearance sphere, retain
        # the observed line. Coincident tips have no preferred direction.
        direction = axis / length if length else np.array([1.0, 0.0, 0.0])
        if distance and (not length or observed @ direction < min(distance, _MIN_CENTER_M)):
            direction = observed / distance
        # Round outward, then translate the symmetric pair together at a wall.
        half = direction * (_MIN_CENTER_M / 2 + math.ulp(float(_UPPER.max())))
        center = np.clip(goal.mean(axis=0), _LOWER + abs(half), _UPPER - abs(half))
        goal = np.clip([center - half, center + half], _LOWER, _UPPER)

    delta = goal - current
    longest = max(math.hypot(*d) for d in delta)
    if longest > _STEP_M:
        # Leave room for rounding when adding the displacement to an absolute pose.
        step = max(0.0, _STEP_M - 2 * math.ulp(float(abs(current).max())))
        goal = current + delta * (step / longest)
    hold = prev.copy()
    for pos, target in zip(_POSITIONS, goal, strict=True):
        hold[pos] = target
    return hold


@dataclass
class _HistoryTurn:
    text: str
    images: list[str]

    def token_budget(self) -> int:
        # Conservative allowance for 512x384 encoded vision inputs and UTF-8 text.
        return len(self.text.encode()) + len(self.images) * 512 + 16


class MiddlewareBridge:
    def __init__(
        self,
        *,
        enable_gate: bool,
        enable_recovery: bool,
        enable_safety_shield: bool,
        enable_context_compression: bool,
    ) -> None:
        limits = SafetyLimits(
            max_delta_step_m=_STEP_M,
            workspace=WorkspaceBounds(
                workspace_id="dual-x5-ee",
                x_min=_LOWER[0],
                x_max=_UPPER[0],
                y_min=_LOWER[1],
                y_max=_UPPER[1],
                z_min=_LOWER[2],
                z_max=_UPPER[2],
            ),
        )
        self._shield = SafetyShieldMiddleware(limits=limits) if enable_safety_shield else None
        self._gate = (
            ConsistencyGateMiddleware(sensor_requirements=("cam_head", "proprio"))
            if enable_gate
            else None
        )
        self._ledger = CompletedActionLedger() if enable_recovery else None
        self._engine = (
            ContextEngine(keep_recent_turns=2, max_summary_chars=160)
            if enable_context_compression
            else None
        )
        self._raw_history: deque[_HistoryTurn] = deque()
        self._keyframes: deque[str] = deque(maxlen=2)
        self._turn = 0
        self._steps = 0
        self._returning = False
        self._stalled = [0, 0]
        self._frozen = 0
        self._retreat_offsets: list[int] = []
        self._repair = ""
        self._verified: set[str] = set()
        self._carry_source: dict[str | None, str] = {}
        self._relocalize = ""
        self._nodes: dict[str, ActionNode] = {}
        self._regions: dict[str, tuple[str, tuple[float, float]]] = {}
        self._retries: dict[str, int] = {}
        self._exhausted: set[str] = set()
        self._last_evidence = ""
        self.metrics = dict.fromkeys(
            (
                "safety_blocks",
                "safety_clips",
                "g3_interventions",
                "g4_recoveries",
                "completed_resubmissions",
                "duplicate_dispatches",
                "manipulation_dispatches",
                "g4_duplicate_blocks",
                "ik_stall_blocks",
                "visual_stall_blocks",
                "stagnant_steps",
                "context_compressions",
                "verified_subgoals",
            ),
            0,
        )

    def _ctx(
        self, action: ActionPayload, *, error: float = 0.0, frozen_image: bool = False
    ) -> ActionContext:
        obs = ObservationPayload(
            observation_id=f"rgb-{self._steps}",
            episode_id="current",
            step_index=self._steps,
            sim_time_s=self._steps / 25,
            wall_time_s=0.0,
            context_hash="robodojo",
            available_sensors=("cam_head", "proprio"),
            sensor_status="UNKNOWN" if frozen_image else "VALID",
        )
        return ActionContext("current", "robodojo", obs, action, geometric_error_bound_m=error)

    def condition_chunk(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        prev = np.asarray(state, dtype=float).copy()
        out = np.array(actions, dtype=float, copy=True)
        if prev.shape != (16,) or not np.all(np.isfinite(prev)):
            raise ValueError("missing finite 16D proprioception")
        if out.ndim != 2 or out.shape[1] != 16 or not len(out):
            raise ValueError("expected a non-empty (T,16) EE chunk")
        if self._shield is None:
            return out
        for off in (0, 8):
            q = prev[off + 3 : off + 7]
            norm = math.hypot(*q)
            if norm < 1e-6:
                raise ValueError("invalid observed quaternion")
            q /= norm
            prev[off + 7] = np.clip(prev[off + 7], 0.0, 1.0)
        if not _outside(prev) and math.dist(prev[:3], prev[8:11]) >= _MIN_CENTER_M:
            self._returning = False
        for frame in out:
            clipped = 0
            blocked = not np.all(np.isfinite(frame)) or any(
                math.hypot(*frame[off + 3 : off + 7]) < 1e-6 for off in (0, 8)
            )
            if blocked:
                frame[:] = prev
            for off in (0, 8):
                pos = slice(off, off + 3)
                target = np.clip(frame[pos], _LOWER, _UPPER)
                delta = target - prev[pos]
                distance = math.hypot(*delta)
                if distance > _STEP_M:
                    target = prev[pos] + delta * (_STEP_M / distance)
                if np.any(np.abs(target - frame[pos]) > 1e-8):
                    clipped += 1
                frame[pos] = target
                quat = frame[off + 3 : off + 7]
                quat /= math.hypot(*quat)
                frame[off + 7] = np.clip(frame[off + 7], 0.0, 1.0)
            decision = self._check_frame(prev, frame)
            if self._returning or decision.outcome != "ALLOW":
                blocked = True
                frame[:] = prev
                if self._returning or _outside(prev):
                    frame[:] = self._return_step(prev)
                    clipped = sum(not np.array_equal(prev[pos], frame[pos]) for pos in _POSITIONS)
            self.metrics["safety_blocks"] += int(blocked)
            self.metrics["safety_clips"] += clipped
            prev = frame.copy()
        return out

    def _return_step(self, prev: np.ndarray) -> np.ndarray:
        hold = _reentry_step(prev)
        check = self._check_frame(prev, hold)
        before = math.dist(prev[:3], prev[8:11])
        after = math.dist(hold[:3], hold[8:11])
        if check.outcome != "ALLOW":
            # A bounded step may still be outside. Preflight also samples
            # the starting tips, which can already be too close. Permit only
            # recovery of these inherited violations, never a new violation.
            if check.reasons == ("WORKSPACE_BOUND_EXCEEDED",):
                if not _outside(prev) or after < min(before, _MIN_CENTER_M):
                    return prev
            elif check.reasons == ("BIMANUAL_CAPSULE_SEPARATION_VIOLATION",):
                if before >= _MIN_CENTER_M or after <= before:
                    return prev
            else:
                return prev
        self._returning = _outside(hold) or after < _MIN_CENTER_M
        return hold

    def _check_frame(self, prev: np.ndarray, frame: np.ndarray) -> MiddlewareDecision:
        assert self._shield is not None
        safe, gap = preflight_dual_arm(
            left_current=_capsule(prev[:3]),
            right_current=_capsule(prev[8:11]),
            left_target=_capsule(frame[:3]),
            right_target=_capsule(frame[8:11]),
        )
        action = ActionPayload(
            action_id="ee-shield",
            kind="action_chunk",
            chunk=tuple({"target_pose": _xyz(frame[pos])} for pos in _POSITIONS),
        )
        ctx = self._ctx(action)
        ctx.metadata["dual_arm_preflight"] = {
            "safe": safe and gap >= _MIN_GAP_M,
            "min_distance_m": gap,
        }
        return self._shield.before_action(ctx)

    def observe_block(
        self,
        before: np.ndarray,
        commanded_end: np.ndarray,
        after: np.ndarray,
        head_before: np.ndarray,
        head_after: np.ndarray,
        *,
        num_steps: int = 1,
    ) -> bool:
        self._steps += num_steps
        moving: list[int] = []
        failed: list[int] = []
        changed = visual_changed(head_before, head_after)
        for arm, pos in enumerate(_POSITIONS):
            expected = float(np.linalg.norm(commanded_end[pos] - before[pos]))
            measured = float(np.linalg.norm(after[pos] - before[pos]))
            # A tracked 1 cm move can expose a frozen RGB stream too. Holds and
            # tiny settling adjustments provide insufficient visual evidence.
            wanted = expected > 0.005
            stalled = expected > 0.03 and measured < 0.005
            self._stalled[arm] = self._stalled[arm] + 1 if stalled else 0
            if wanted:
                moving.append(arm)
            if stalled:
                failed.append(arm)
        frozen = bool(moving) and not changed
        self._frozen = self._frozen + 1 if frozen else 0
        self.metrics["ik_stall_blocks"] += bool(failed)
        self.metrics["visual_stall_blocks"] += frozen
        self.metrics["stagnant_steps"] += num_steps if frozen or failed else 0
        self._last_evidence = hashlib.sha256(
            head_after[::8, ::8].tobytes() + after.tobytes()
        ).hexdigest()
        if self._gate is None:
            return False
        repeated = [i for i in moving if self._stalled[i] >= 2 or self._frozen >= 2]
        if not repeated:
            return False
        residual = max(
            float(np.linalg.norm(commanded_end[_POSITIONS[i]] - after[_POSITIONS[i]]))
            for i in repeated
        )
        ctx = self._ctx(
            ActionPayload(action_id="verify-ee", kind="eef_pose"),
            error=residual,
            frozen_image=self._frozen >= 2,
        )
        if self._gate.before_action(ctx).outcome == "ALLOW":
            return False
        self.metrics["g3_interventions"] += 1
        self._retreat_offsets = [i * 8 for i in repeated]
        self._stalled, self._frozen = [0, 0], 0
        self._relocalize = "G3: motion stalled. Re-localize from current RGB after bounded lift."
        return True

    def retreat(self, state: np.ndarray) -> np.ndarray:
        frames = np.repeat(np.asarray(state, dtype=float)[None, :], 4, axis=0)
        for off in self._retreat_offsets:
            frames[:, off + 2] = np.minimum(frames[:, off + 2] + np.arange(1, 5) * 0.008, _UPPER[2])
        return frames

    def _step_id(self, kind: str, arm: str | None, xy: tuple[float, float] | None) -> str:
        if xy is None:
            return f"{kind}:{arm}"
        # Small relocalization jitter must not dispatch an already completed subgoal.
        skill_context = self._skill_context(kind, arm)
        for step, (skill, center) in self._regions.items():
            if skill == skill_context and math.dist(center, xy) <= 0.025:
                return step
        return f"{skill_context}@({xy[0]:.3f},{xy[1]:.3f})"

    def _skill_context(self, kind: str, arm: str | None) -> str:
        # Several different items may legitimately share one placement destination.
        if kind == "MOVE_AND_PLACE" and arm in self._carry_source:
            return f"{kind} from {self._carry_source[arm]}"
        return kind

    def allow_primitive(
        self, kind: str, arm: str | None, target_xy: tuple[float, float] | None
    ) -> bool:
        if kind not in _EFFECT_ACTIONS or target_xy is None:
            return True
        step = self._step_id(kind, arm, target_xy)
        duplicate = step in self._verified
        # Count submissions identically in both arms of the ablation. The observer
        # never sends its state to the planner when recovery is disabled.
        self.metrics["completed_resubmissions"] += int(duplicate)
        if self._ledger is not None:
            if not self._ledger.audit_dispatch(step, {step: True}):
                self.metrics["g4_duplicate_blocks"] += 1
                return False
            if step in self._exhausted:
                return False
        self.metrics["manipulation_dispatches"] += 1
        self.metrics["duplicate_dispatches"] += int(duplicate)
        return True

    def finish_primitive(
        self,
        kind: str,
        arm: str | None,
        target_xy: tuple[float, float] | None,
        *,
        visual_change: bool,
        success: bool,
    ) -> None:
        """Commit visually verified effects and schedule local repair of failed effects."""
        if kind not in _EFFECT_ACTIONS or target_xy is None:
            return
        step = self._step_id(kind, arm, target_xy)
        node = ActionNode(step, kind, True, (), (step,), ())
        self._nodes[step] = node
        self._regions.setdefault(step, (self._skill_context(kind, arm), target_xy))
        verified = success and visual_change and bool(self._last_evidence)
        if verified:
            self._verified.add(step)
            if kind == "APPROACH_AND_GRASP":
                self._carry_source[arm] = step
        if self._ledger is None:
            return
        if verified:
            self._ledger.record_committed(node, self._steps / 25, self._last_evidence)
            self.metrics["verified_subgoals"] = len(self._ledger.summary()["committed_steps"])
            self._repair = ""
            return
        retries = self._retries.get(step, 0)
        plan = EffectDependencyPlanner(self._nodes.values(), _EFFECT_ACTIONS).plan(
            self._ledger,
            [step],
            retries_used=retries,
            now_sim_s=self._steps / 25,
            recovery_deadline_sim_s=math.inf,
        )
        if plan.mode == "LOCAL_BOUNDED":
            self._repair = f"Repair only the failed step {step}. Keep verified effects intact."
            self.metrics["g4_recoveries"] += 1
            self._retries[step] = retries + 1
        else:
            self._exhausted.add(step)
            self._repair = f"Retry budget exhausted for {step}. Reassess the scene before acting."

    def remember(self, text: str, images: list[str], *, accepted: bool = True) -> None:
        self._turn += 1
        if self._engine is None:
            self._raw_history.append(_HistoryTurn(text, list(images)))
            while (
                self._raw_history
                and sum(t.token_budget() for t in self._raw_history) > _HISTORY_TOKEN_BUDGET
            ):
                self._raw_history.popleft()
        else:
            self._engine.append(TurnRecord(self._turn, self._steps / 25, "plan", text, accepted))
            self.metrics["context_compressions"] = self._engine.compressions_performed
            if images:
                self._keyframes.append(images[0])

    def context(self) -> tuple[str, list[str]]:
        if self._engine is None:
            history = "\n".join(t.text for t in self._raw_history)
            images = [image for t in self._raw_history for image in t.images]
        else:
            compact = self._engine.render_prompt_history()
            history = "\n".join(
                [
                    compact["summary"],
                    *(
                        ("OK " if turn["ok"] else "NO ") + turn["fb"]
                        for turn in compact["recent_turns"]
                    ),
                ]
            )
            images = list(self._keyframes)
        if self._ledger is not None:
            completed = list(self._ledger.summary()["committed_steps"])
            history += "\nVerified subgoals and protected regions (table XY metres): " + json.dumps(
                completed
            )
            if self._repair:
                history += "\n" + self._repair
        if self._relocalize:
            history += "\n" + self._relocalize
            self._relocalize = ""
        return history, images


@dataclass(frozen=True)
class VisualVerdict:
    outcome: str
    confidence: float
    evidence: str


@dataclass(frozen=True)
class Effect:
    prior_outcome: str
    evidence: str
    confidence: float
    head_energy: float
    wrist_energy: float
    arrival_error_m: float
    lift_m: float
    tracking_miss_fraction: float
    grip_feedback: float


class ZeroGTVisualEffectVerifier:
    """Joint evidence from RGB, measured jaw travel and a separate visual review.

    The evaluator's solver counts stay offline. Online tracking misses are a proxy,
    not a claim about private IK results. Jaw feedback alone never proves contact.
    """

    @staticmethod
    def audit_ik(accepted: list[bool], start: int, stop: int) -> dict[str, int | float | bool]:
        """Post-episode solver audit in the evaluator, never an input to the policy."""
        if not 0 <= start < stop or stop * 2 > len(accepted):
            raise ValueError("invalid solver interval")
        calls = (stop - start) * 2
        rejected = accepted[start * 2 : stop * 2].count(False)
        ratio = rejected / calls
        return dict(
            calls=calls, rejected=rejected, rejection_rate=ratio, over_threshold=ratio > 0.15
        )

    @staticmethod
    def energy(before: np.ndarray, after: np.ndarray, uv: tuple[int, int], radius: int) -> float:
        x, y = uv
        region = np.s_[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
        delta = np.abs(before[region].astype(float) - after[region].astype(float))
        if not delta.size:
            return 0.0
        return float(np.maximum(delta - 8, 0).mean() / 255)

    def verify(
        self,
        *,
        kind: str,
        before: dict[str, np.ndarray],
        after: dict[str, np.ndarray],
        uv: tuple[int, int],
        arm: str,
        arrival_error_m: float,
        lift_m: float,
        tracking_miss_fraction: float,
        grip_feedback: float,
        judgment: VisualVerdict,
        overlap: float | None = None,
        occupancy: float = 0.0,
    ) -> Effect:
        wrist = f"cam_{arm}_wrist"
        head = self.energy(before["cam_head"], after["cam_head"], uv, 48)
        hand = self.energy(before[wrist], after[wrist], (320, 240), 108)
        pick = kind == "APPROACH_AND_GRASP"
        place = kind == "MOVE_AND_PLACE"
        grip_ok = (not pick or grip_feedback < 0.86) and (not place or grip_feedback > 0.75)
        tracking = (
            0 <= arrival_error_m < 0.025
            and 0 <= tracking_miss_fraction <= 0.15
            and (not pick or lift_m > 0.045)
            and grip_ok
        )
        outcome = "uncertain"
        reason = judgment.evidence
        if not tracking:
            outcome = "failed"
            reason = "short motion, untracked pose or jaw mismatch"
        elif (
            pick
            and overlap is not None
            and overlap > 0.63
            and occupancy > 0.08
            and grip_feedback > 0.002
            and head > 0.009
            and hand > 0.009
            and lift_m > 0.075
        ):
            outcome = "succeeded"
            reason = "persistent wrist silhouette and nonempty jaw during lift"
        elif pick and overlap is not None and overlap < 0.42 and grip_feedback < 0.002:
            outcome = "failed"
            reason = "lost wrist silhouette after closure"
        elif judgment.confidence >= 0.65 and judgment.outcome == "failed":
            outcome = "failed"
        elif (
            judgment.confidence >= 0.8
            and judgment.outcome == "succeeded"
            and head > 0.009
            and hand > 0.009
        ):
            outcome = "succeeded"
        return Effect(
            outcome,
            reason,
            judgment.confidence,
            head,
            hand,
            arrival_error_m,
            lift_m,
            tracking_miss_fraction,
            grip_feedback,
        )
