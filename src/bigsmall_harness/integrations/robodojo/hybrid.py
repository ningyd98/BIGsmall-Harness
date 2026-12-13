"""One fresh observation per action block, and an independent review after each effect."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from bigsmall_harness.evaluation.responses_ledger import BudgetDenied
from bigsmall_harness.models.gateway import ModelUnavailableError

from .actions import (
    KINDS,
    OFF,
    Fine,
    Home,
    Manipulation,
    MoveGraspPoint,
    Plan,
    Review,
    Stage,
    Target,
    Transfer,
    geometry_proposals,
    ground,
    resolve_relation,
)
from .camera_geometry import annotate_camera
from .direct_eef import (
    JAW_DEPTH_M,
    TABLETOP_FLOOR_Z,
    flange_to_grasp_values,
    grasp_xyz,
    interpolate_grasps,
)
from .middleware_bridge import VisualVerdict, ZeroGTVisualEffectVerifier
from .omlx_planner import CAMERAS, _jpeg
from .policy import BigSmallRoboDojoPolicy, Block, Config, action_dict
from .routing import Options, Planner, Signals, route
from .servo import Patch, held_overlap, patches, wrist_view

PLAN_PROMPT = """Execute one subgoal. Top: head. Bottom: left & right wrists. Answer ONLY JSON.
Pick one primitive by meaning. Copy a CURRENT suggested transfer when possible:
Stack = nest or stack one free item on a common support. Leave completed piles alone.
Enclose = cover X WITH Y: pick Y, move above X, keep it inverted. Cover before uncovering.
Pick = any other transfer (including uncovering). Place only if carrying an item.
Slide = push. Orient = separate 6-DoF move or handoff. Home = reset. Done = goal achieved.
All transfers include grasp, lift, carry, release, retract. u,v = source centre (head grid
0..1000 right/down), end_u,end_v = DIFFERENT destination centre. Controller handles wide rims.
Use left arm x<0, right arm x>0. Jaw heights above table in mm, allow support clearance.
For round items yaw_deg=0. For irrelevant fields use zeros. Required format:
{"primitive":"Pick","arm":"left","u":0,"v":0,"end_u":0,"end_v":0,
"height_mm":40,"release_mm":78,"yaw_deg":0}"""
DIRECT_PROMPT = """Only JSON. Use MoveGraspPoint for 6-DoF control of one or both X5 arms.
Example {"primitive":"MoveGraspPoint","right":{"dz":10,"dyaw":5,"gripper":0}}.
Name x,y,z in world metres, pitch_deg,roll_deg,yaw_deg about X,Y,Z relative to straight
down or dx,dy,dz in mm, dpitch,droll,dyaw in degrees. Unnamed axes hold.
0 closed 1 open. Table z=.765. Use the idle wrist for inspection if occluded."""
FINE_PROMPT = """Correct one hover from the active wrist RGB. Red reticle predicts vertical landing.
Ticks roughly 10 mm. At yaw 0, image right is +X and up is +Y. Return ONLY JSON
{"dx":0,"dy":0,"dz":0,"dyaw":0,"confidence":0.8}. World mm, degrees. Max 25 mm and
15 degrees. Align the grip, not the carried object. For rim pinch keep one jaw inside.
If the destination is obscured or already aligned keep zeros. Never hallucinate a correction."""
REVIEW_PROMPT = """Review the intended effect. Top row head, bottom active wrist. BEFORE left,
AFTER right. Pick succeeds only if the intended item is visibly carried off the table between
fingers. Empty closure, wrong object, slipped item, or item left in place means failed.
Place requires visible release at intended target. A moving arm alone proves nothing.
Only JSON {"outcome":"failed","evidence":"brief reason under 100 characters","confidence":0.9}.
Use succeeded, failed or uncertain. Give confidence 0..1."""


def comparison(
    before: dict[str, np.ndarray], after: dict[str, np.ndarray], wrist: str, width: int
) -> str:
    rows = [np.concatenate([before[name], after[name]], axis=1) for name in ("cam_head", wrist)]
    im = Image.fromarray(np.concatenate(rows))
    return _jpeg(im.resize((width * 3 // 2, width * 9 // 8), Image.Resampling.LANCZOS))


class HybridPolicy(BigSmallRoboDojoPolicy):
    def __init__(self, agent_config: str | Path, telemetry_dir: str | Path) -> None:
        self.options = Options.model_validate(yaml.safe_load(Path(agent_config).read_text()))
        self.directory = Path(telemetry_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = Config(
            model=self.options.model,
            enable_gate=True,
            enable_recovery=True,
            enable_context_compression=True,
            enable_safety_shield=True,
        )
        self.running = False

    def reset(self) -> None:
        super().reset()
        self.brain = Planner(self.options, self.directory)
        self.signals = Signals()
        self.stages: list[Stage] = []
        self.last: Stage | None = None
        self.target: Target | None = None
        self.before: dict[str, np.ndarray] = {}
        self.goals: dict[int, float] = {}
        self.carry: dict[int, np.ndarray] = {}
        self.errors: list[float] = []
        self.frame_misses: list[bool] = []
        self.low: float | None = None
        self.force_home = False
        self.settled: np.ndarray | None = None
        self.destination: Target | None = None
        self.initial_regions = ""
        self.support: Patch | None = None
        self.stack_goal: Patch | None = None
        self.stats["bindings"] = []
        self.rejections = 0
        self.failed_xy: dict[int, tuple[float, float]] = {}
        self.stats.update(
            g3_offsets=0,
            cloud_calls=0,
            cloud_cost_nusd=0,
            effects=[],
            mode=self.options.mode,
            tracking_misses=0,
            tracking_blocks=0,
        )

    def update_obs(self, obs: dict[str, Any]) -> None:
        super().update_obs(obs)
        if self.target and self.pending and self.state is not None:
            index = self.stats["observed_frames"] - self.pending.observations - 1
            i = self.target.off
            command = self.pending.command[index, i : i + 7]
            miss = math.dist(grasp_xyz(command), grasp_xyz(self.state[i : i + 7])) >= 0.025
            self.frame_misses.append(miss)
        if self.stats["observed_frames"] == 1:
            assert self.state is not None
            self.goals = {i: float(self.state[i + 7]) for i in (0, 8)}
            signature = hashlib.sha256(self.state.round(4).tobytes())
            for c in CAMERAS:
                signature.update(self.views[c].tobytes())
            self.stats["initial_rgb_state_sha256"] = signature.hexdigest()
            self.stats["instruction"] = self.instruction

    def _ask(
        self, role: str, system: str, prompt: str, views: list[str]
    ) -> Plan | Transfer | Review | Fine | None:
        info: dict[str, Any] = {"frame": self.stats["observed_frames"] - 1}
        decoder: Any = {
            "plan": Transfer,
            "direct": MoveGraspPoint,
            "align": Fine,
            "verify": Review,
        }[role]
        schema = decoder.model_json_schema()
        try:
            decision = route(self.options, self.brain.used, role, self.instruction, self.signals)
            text = self.brain.request(decision, role, system, prompt, views, schema, info)
            clean = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
            value = decoder.model_validate_json(clean)
            info["decision"] = value.model_dump(exclude_none=True)
            if isinstance(value, (Transfer, Fine, Review, Home, MoveGraspPoint, Manipulation)):
                return value
            raise ValueError("invalid answer")
        except (ModelUnavailableError, BudgetDenied, ValueError) as exc:
            if isinstance(exc, BudgetDenied):
                self.force_home = True
                if "route_tier" not in info:
                    self.stats["quota_reached"] = True
                    return None
                self.stats["budget_stop"] = str(exc)
                info["error"] = "transport"
            else:
                info["error"] = "transport" if isinstance(exc, ModelUnavailableError) else "schema"
            info["exception"] = type(exc).__name__
            if exc.__cause__:
                info["cause"] = type(exc.__cause__).__name__
                http_status = getattr(getattr(exc.__cause__, "response", None), "status_code", None)
                if http_status:
                    info["http_status"] = http_status
            self.stats["parse_errors" if info["error"] == "schema" else "transport_errors"] += 1
            self.signals.schema_valid = False
            self.feedback = "Previous response unavailable. Use exactly the requested JSON."
            return None
        finally:
            if "route_tier" in info:
                self.stats["inferences"].append(info)
                self.stats["vlm_calls"] += 1
                self.stats["vlm_responses"] += int(info["error"] != "transport")
                self.stats["images_sent_count"] += info["images"]
                for key in ("prompt_tokens", "completion_tokens", "cloud_cost_nusd", "cloud_calls"):
                    self.stats[key] += info.get(key) or 0
                self.stats["cloud_cost_usd"] = self.stats["cloud_cost_nusd"] / 1e9
                self.stats["latency_ms"].append(info["latency_ms"])
                with (self.directory / "routing_trace.jsonl").open("a") as stream:
                    stream.write(json.dumps(info, allow_nan=False) + "\n")

    def _summary(self, state: np.ndarray) -> str:
        lines = []
        for arm, i in OFF.items():
            pose = flange_to_grasp_values(state[i : i + 7])
            summary = " ".join(f"{k}={v:.4f}" for k, v in pose.items())
            lines.append(f"{arm} {summary} gripper={state[i + 7]:.2f} carrying={i in self.carry}")
        return "\n".join(lines)

    def _choose(self, state: np.ndarray) -> None:
        history, _ = self.bridge.context()
        regions = patches(self.views["cam_head"])
        candidates = " ".join(f"{p.color}{p.grid()}" for p in regions)
        if not self.initial_regions:
            self.initial_regions = candidates
        proposals = geometry_proposals(regions, self.support)
        feasible = "\n".join(
            name + ": " + " ".join(f"{a.color}{a.grid()} -> {b.color}{b.grid()}" for a, b in pairs)
            for name, pairs in proposals.items()
            if pairs
        )
        prompt = (
            f"Initial colours (memory): {self.initial_regions}\n"
            f"Instruction: {self.instruction.split('## Scoring')[0]}\n{self._summary(state)}\n"
            f"{history[-400:]}\n{self.feedback}\nCurrent RGB centres: {candidates}\n"
            f"Possible transfers by relation (source -> destination):\n{feasible}\n"
            f"Follow: {self.instruction.splitlines()[0]}"
        )
        width = self.options.image_width
        height = width * 3 // 4
        panel = Image.new("RGB", (width, height + height // 2))
        for camera, w, xy in zip(
            CAMERAS,
            (width, width // 2, width // 2),
            ((0, 0), (0, height), (width // 2, height)),
            strict=True,
        ):
            panel.paste(annotate_camera(self.views[camera], camera, width=w), xy)
        views = [_jpeg(panel)]
        choice = self._ask("plan", PLAN_PROMPT, prompt, views)
        if not isinstance(choice, Transfer):
            return
        relation = choice.primitive
        resolved = resolve_relation(choice, proposals, self.instruction)
        if resolved is None:
            self.feedback = "No free pair visible for that action. Inspect progress or finish."
            self.signals.ledger_valid = False
            self._home(False)
            return
        choice = resolved
        self.stats["bindings"].append(
            dict(
                frame=self.stats["observed_frames"] - 1,
                relation=relation,
                bound=choice.model_dump(),
            )
        )
        plan: Plan
        if choice.primitive in ("Home", "Done"):
            plan = Home(primitive=choice.primitive)
        elif choice.primitive == "Orient":
            direct = self._ask("direct", DIRECT_PROMPT, prompt, views)
            if not isinstance(direct, MoveGraspPoint):
                return
            plan = direct
        else:
            plan = choice.action()
        self.signals = Signals(initial=False)
        self.feedback = ""
        if isinstance(plan, Home):
            self._home(plan.primitive == "Done")
            return
        if isinstance(plan, MoveGraspPoint):
            poses = plan.poses(state)
            moved = {i: p.copy() for i, p in poses.items()}
            for i, p in moved.items():
                p[7] = self.goals[i]
            self.stages = [Stage("direct", moved)]
            if any(abs(p[7] - moved[i][7]) > 0.01 for i, p in poses.items()):
                self.stages.extend([Stage("grip", poses, 6), Stage("settle", poses, 5)])
        else:
            i = OFF[plan.arm]
            if plan.primitive == "Place" and i not in self.carry and self.goals[i] > 0.7:
                self.feedback = "Empty open hand. Pick first. Use carrying arm for Place."
                self.signals.ledger_valid = False
                return
            target = ground(plan, regions, self.carry.get(i, np.zeros(2)))
            if not self.bridge.allow_primitive(KINDS[plan.primitive], plan.arm, target.xy):
                self.stats["middleware_holds"] += 1
                self.rejections += 1
                if self.rejections >= 2:
                    self._home(False)
                    self.rejections = 0
                self.feedback = "Protected or exhausted location. Choose another visible subgoal."
                self.signals.ledger_valid = False
                return
            if plan.primitive == "Pick":
                dest = choice.destination()
                support = ground(dest, regions, target.offset)
                self.stack_goal = support.patch if relation == "Stack" else None
                if np.linalg.norm(target.offset) > 0.01:
                    support.point[2] = max(support.point[2], target.point[2] + 0.042)
                else:
                    support.point[2] = max(support.point[2], target.point[2] + 0.012)
                if math.dist(support.xy, target.xy) > 0.025:
                    self.destination = support
            self.rejections = 0
            self.settled = None
            self.target = target
            self.errors = []
            self.frame_misses = []
            self.low = None
            self.before = {k: v.copy() for k, v in self.views.items()}
            self.stages = [target.hover(self.goals[i])]
        self.bridge.remember(plan.model_dump_json(exclude_none=True), [])

    def _home(self, done: bool) -> None:
        assert self.home is not None
        self.stages = [Stage("home", {i: self.home[i : i + 8].copy() for i in (0, 8)})]
        self.done = done

    def _align(self, target: Target, state: np.ndarray) -> None:
        wrist = self.views[f"cam_{target.plan.arm}_wrist"]
        depth = float(grasp_xyz(state[target.off : target.off + 7])[2] - target.point[2])
        prompt = (
            f"{target.plan.model_dump_json(exclude_none=True)}\n{self._summary(state)}\n"
            f"Landing xyz {target.point.round(4)}. Rim offset m {target.offset.round(3)}."
        )
        result = self._ask(
            "align",
            FINE_PROMPT,
            prompt,
            [_jpeg(wrist_view(wrist, depth, self.options.image_width))],
        )
        if not isinstance(result, Fine):
            self.target = None
            self.destination = None
            return
        self.signals.confidence = result.confidence
        point = target.refine(result, wrist, state)
        previous = self.failed_xy.pop(target.off, None)
        if (
            previous is not None
            and math.dist(previous, target.xy) < 0.025
            and target.plan.primitive == "Pick"
        ):
            # An empty lift followed by a fresh observation at the same site:
            # lower one quarter of a fingertip depth, but stay above the floor.
            original = float(point[2])
            point[2] = max(TABLETOP_FLOOR_Z, original - JAW_DEPTH_M / 4)
            if point[2] < original:
                self.stats["g3_offsets"] += 1
                self.stats["inferences"][-1]["g3_depth_offset_m"] = point[2] - original
        self.stats["inferences"][-1].update(landing_xyz=point.tolist())
        self.stages = target.finish(point, self.goals[target.off])

    def _review(self, target: Target, state: np.ndarray) -> None:
        i = target.off
        wrist = f"cam_{target.plan.arm}_wrist"
        kind = KINDS[target.plan.primitive]
        prompt = f"Verify ONLY this {target.plan.primitive} by {target.plan.arm} arm. "
        if target.patch:
            prompt += f"Target RGB colour {target.patch.color}. "
        if target.plan.primitive == "Pick":
            prompt += "Is the item still pinched at lift? No release or placement expected yet."
        else:
            prompt += f"Destination near head pixel {target.uv} of 640x480."
        overlap = None
        occupancy = 0.0
        if self.settled is not None and target.patch:
            overlap, occupancy = held_overlap(self.settled, self.views[wrist], target.patch.color)
        review = self._ask(
            "verify",
            REVIEW_PROMPT,
            prompt,
            [comparison(self.before, self.views, wrist, self.options.image_width)],
        )
        if not isinstance(review, Review):
            review = Review(outcome="uncertain", confidence=0.0, evidence="no review")
        lift = 0.0 if self.low is None else float(grasp_xyz(state[i : i + 7])[2] - self.low)
        effect = ZeroGTVisualEffectVerifier().verify(
            kind=kind,
            before=self.before,
            after=self.views,
            uv=target.uv,
            arm=target.plan.arm,
            arrival_error_m=max(self.errors, default=1.0),
            lift_m=lift,
            tracking_miss_fraction=sum(self.frame_misses) / max(1, len(self.frame_misses)),
            grip_feedback=float(state[i + 7]),
            judgment=VisualVerdict(**review.model_dump()),
            overlap=overlap,
            occupancy=occupancy,
        )
        success = effect.prior_outcome == "succeeded"
        self.bridge.finish_primitive(
            kind,
            target.plan.arm,
            target.xy,
            visual_change=(effect.head_energy > 0.009 and effect.wrist_energy > 0.009),
            success=success,
        )
        self.stats["effects"].append(
            dict(
                frame=self.stats["observed_frames"] - 1,
                kind=kind,
                arm=target.plan.arm,
                xy=target.xy,
                closed_lift_iou=overlap,
                wrist_occupancy=occupancy,
                **asdict(effect),
            )
        )
        self.signals.failure = effect.prior_outcome == "failed"
        self.signals.confidence = min(self.signals.confidence, effect.confidence)
        self.signals.transition = success and target.plan.primitive != "Pick"
        self.feedback = f"{target.plan.primitive} {effect.prior_outcome}: {effect.evidence}."
        if self.signals.failure:
            if target.plan.primitive == "Pick" and lift > 0.075 and state[i + 7] < 0.002:
                self.failed_xy[i] = target.xy
            self.feedback += " Re-localize, correct the approach and avoid repeating a miss."
        if target.plan.primitive == "Pick" and success:
            self.carry[i] = target.offset
            self.feedback += " Place now using that arm."
        elif target.plan.primitive == "Place" or self.signals.failure:
            if target.plan.primitive == "Place" and success and self.stack_goal:
                self.support = self.stack_goal
            self.carry.pop(i, None)
        self.bridge.remember(self.feedback, [], accepted=success)
        self.target = None
        self.settled = None
        dest, self.destination = self.destination, None
        if success and target.plan.primitive == "Pick" and dest:
            if self.bridge.allow_primitive(KINDS["Place"], dest.plan.arm, dest.xy):
                self.target = dest
                self.before = {k: v.copy() for k, v in self.views.items()}
                self.low = None
                self.errors = []
                self.frame_misses = []
                self.stages = [dest.hover(self.goals[i])]
                self.bridge.remember(dest.plan.model_dump_json(exclude_none=True), [])
        elif target.plan.primitive == "Place" and self.goals[i] > 0.75:
            self._home(False)

    def _advance(self, state: np.ndarray) -> None:
        stalled = self._feedback()
        target = self.target
        if self.last:
            error = max(
                math.dist(grasp_xyz(p), grasp_xyz(state[i : i + 7]))
                for i, p in self.last.poses.items()
            )
            self.stats["blocks"][-1]["grasp_error_m"] = error
            self.signals.misses = self.signals.misses + 1 if error >= 0.025 else 0
            self.stats["tracking_blocks"] += 1
            self.stats["tracking_misses"] += int(error >= 0.025)
            if target:
                self.errors.append(error)
                if self.last.name == "settle":
                    self.settled = self.views[f"cam_{target.plan.arm}_wrist"].copy()
                if self.last.name == "descend":
                    self.low = float(grasp_xyz(state[target.off : target.off + 7])[2])
            if error >= 0.025 or stalled:
                self.stages.clear()
                self.feedback = f"Missed {self.last.name} by {error * 1000:.0f} mm. Reposition."
                self.signals.stalled = True
                if target:
                    self.errors.append(max(error, 0.025))
                    self._review(target, state)
                if stalled:
                    return
            elif target and self.last.name == "hover":
                self._align(target, state)
            elif target and not self.stages:
                self._review(target, state)
        if self.force_home and not self.done:
            self._home(True)
        if not self.done and not self.stages:
            self._choose(state)

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self.state is None or not self.running:
            raise RuntimeError("fresh observation required")
        state = self.state
        n = self.bridge.metrics["g3_interventions"]
        try:
            self._advance(state)
        except ValueError:
            self.stats["geometry_errors"] += 1
            self.signals.schema_valid = False
            self.target = None
            self.destination = None
            self.stages.clear()
            self.feedback = "Invalid geometric target. Re-plan."
        held = state.copy()
        for i, g in self.goals.items():
            held[i + 7] = g
        self.last = None
        if n < self.bridge.metrics["g3_interventions"]:
            name = "G3_RETREAT"
            commands = self.bridge.retreat(held)
        elif self.stages:
            self.last = self.stages.pop(0)
            name = self.last.name
            commands = interpolate_grasps(held, self.last.poses)
            if self.last.dwell:
                commands = np.repeat(commands[-1:], self.last.dwell, axis=0)
            for i, p in self.last.poses.items():
                self.goals[i] = float(p[7])
        else:
            name = "hold"
            commands = np.tile(held, (16 if self.done else 8, 1))
        chunk = self.bridge.condition_chunk(state, commands)
        self.pending = Block(
            chunk,
            state.copy(),
            self.views["cam_head"].copy(),
            self.stats["observed_frames"],
            commands[-1],
        )
        self.stats["blocks"].append(
            dict(
                kind=name,
                first_frame=self.stats["observed_frames"] - 1,
                start_elapsed_s=time.monotonic() - self.started,
                frames_submitted=len(chunk),
                begin_measured=state.tolist(),
                first_command=chunk[0].tolist(),
                last_command=chunk[-1].tolist(),
            )
        )
        self.stats["action_frames_submitted"] += len(chunk)
        self._snapshot()
        return [action_dict(row) for row in chunk]
