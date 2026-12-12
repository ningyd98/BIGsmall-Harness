"""Single-environment XPolicyLab controller driven by RGB, instruction and proprioception."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from .middleware_bridge import MiddlewareBridge, visual_changed
from .omlx_planner import CAMERAS, OMLXPlanner, Plan, encode_views, history_view
from .primitives import Trajectory, interpolate, trajectory, unit_quat


class Config(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    model: Literal["Qwen3.5-9B-MLX-4bit"]
    enable_gate: bool
    enable_recovery: bool
    enable_safety_shield: bool
    enable_context_compression: bool


def read_state(obs: dict[str, Any]) -> np.ndarray:
    parts = []
    for arm in ("left", "right"):
        pose = np.asarray(obs["state"][f"{arm}_ee_pose"], dtype=float)
        grip = np.asarray(obs["state"][f"{arm}_ee_joint_state"], dtype=float).reshape(-1)
        if pose.shape != (7,) or grip.shape != (1,) or not np.isfinite(np.r_[pose, grip]).all():
            raise ValueError("Invalid observed EE state")
        parts.extend([pose[:3], unit_quat(pose[3:]), np.clip(grip, 0, 1)])
    return np.concatenate(parts)


def action_dict(frame: np.ndarray) -> dict[str, np.ndarray]:
    frame = frame.astype(np.float32)
    return {
        "left_ee_pose": frame[:7],
        "left_ee_joint_state": frame[7:8],
        "right_ee_pose": frame[8:15],
        "right_ee_joint_state": frame[15:16],
    }


@dataclass
class Active:
    plan: Plan
    path: Trajectory
    before: np.ndarray
    tracked: bool = True


@dataclass
class Block:
    command: np.ndarray
    before: np.ndarray
    head: np.ndarray
    observations: int
    requested: np.ndarray


class BigSmallRoboDojoPolicy:
    def __init__(
        self,
        agent_config: str | Path,
        telemetry_dir: str | Path,
        *,
        planner: OMLXPlanner | None = None,
    ) -> None:
        self.config = Config.model_validate(yaml.safe_load(Path(agent_config).read_text()))
        self.directory = Path(os.environ.get("BIGSMALL_TELEMETRY_DIR") or telemetry_dir)
        self.planner = planner or OMLXPlanner(model=self.config.model)
        self.running = False

    def reset(self) -> None:
        if self.running:
            self.finish(status="interrupted_by_reset")
        self.switches = self.config.model_dump(exclude={"model"})
        self.bridge = MiddlewareBridge(**self.switches)
        self.started = time.monotonic()
        self.state: np.ndarray | None = None
        self.home: np.ndarray | None = None
        self.views: dict[str, np.ndarray] = {}
        self.active: Active | None = None
        self.pending: Block | None = None
        self.instruction = ""
        self.feedback = ""
        self.done = False
        self.running = True
        self.episode = uuid.uuid4().hex
        self.stats: dict[str, Any] = {
            "episode_id": self.episode,
            "model": self.config.model,
            "enable_thinking": False,
            "transport_errors": 0,
            **self.switches,
            "status": "running",
            "started_unix_s": time.time(),
            "cloud_cost_usd": 0.0,
            "vlm_calls": 0,
            "images_sent_count": 0,
            "parse_errors": 0,
            "inference_errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": [],
            "inferences": [],
            "observed_frames": 0,
            "action_frames_submitted": 0,
            "blocks": [],
            "ee_actual_distance_m": {"left": 0.0, "right": 0.0},
            "ik_rejects": None,
            "vlm_responses": 0,
            "images_attempted_count": 0,
            "geometry_errors": 0,
            "middleware_holds": 0,
        }

    def update_obs(self, obs: dict[str, Any]) -> None:
        if not self.running:
            raise RuntimeError("reset required before observation")
        state = read_state(obs)
        rgb = {c: np.asarray(obs["vision"][c]["color"]) for c in CAMERAS}
        if any(im.shape != (480, 640, 3) or im.dtype != np.uint8 for im in rgb.values()):
            raise ValueError("All three native RGB frames are required")
        if self.state is None:
            self.home = state.copy()
            self.stats["initial_state"] = state.tolist()
        else:
            for arm, off in (("left", 0), ("right", 8)):
                delta = state[off : off + 3] - self.state[off : off + 3]
                self.stats["ee_actual_distance_m"][arm] += float(np.linalg.norm(delta))
        self.state, self.views = state, rgb
        self.stats["observed_frames"] += 1
        self.instruction = str(obs["instruction"])[:4000]
        details = obs.get("extra_info")
        if isinstance(details, dict) and isinstance(details.get("detailed_instruction"), str):
            self.instruction += "\n" + details["detailed_instruction"][:4000]
        self.stats["instruction_sha256"] = hashlib.sha256(self.instruction.encode()).hexdigest()

    def _snapshot(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"episode-{self.episode}.json"
        self.stats.update(self.bridge.metrics)
        self.stats["tracking_stalls"] = self.bridge.metrics["ik_stall_blocks"]
        self.stats["stalled_steps"] = self.bridge.metrics["stagnant_steps"]
        count = self.bridge.metrics.get("manipulation_dispatches", 0)
        self.stats["completed_resubmission_rate"] = (
            self.bridge.metrics.get("duplicate_dispatches", 0) / count if count else None
        )
        self.stats["elapsed_s"] = time.monotonic() - self.started
        if self.state is not None:
            self.stats["last_state"] = self.state.tolist()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.stats, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        tmp.replace(path)

    def _feedback(self) -> bool:
        block, state = self.pending, self.state
        if block is None or state is None:
            return False
        received = self.stats["observed_frames"] - block.observations
        if received == 0:
            raise RuntimeError("A fresh post-action observation is required")
        executed = min(received, len(block.command))
        command = block.command[executed - 1]
        head = self.views["cam_head"]
        closed = self.bridge.observe_block(
            block.before, command, state, block.head, head, num_steps=executed
        )
        info = self.stats["blocks"][-1]
        info.update(
            observed_steps=executed,
            end_elapsed_s=time.monotonic() - self.started,
            end_measured=state.tolist(),
            g3_intervened=closed,
        )
        if self.active is not None:
            off = 0 if self.active.path.arm == "left" else 8
            error = float(np.linalg.norm(state[off : off + 3] - block.requested[off : off + 3]))
            info["waypoint_position_error_m"] = error
            self.active.tracked &= error <= 0.035 and executed == len(block.command)
        self.pending = None
        if closed and self.active is not None:
            self.active.tracked = False
            self.active.path.waypoints.clear()
            self.feedback = "The action was interrupted for localization. Check current views."
        return closed

    def _assess(self, plan: Plan) -> bool:
        """Verify the preceding effect before dispatching the proposed next plan."""
        prior = self.active
        if prior is None:
            return False
        path, kind = prior.path, prior.plan.primitive
        changed = visual_changed(prior.before, self.views["cam_head"])
        success = prior.tracked and plan.prior_outcome == "verified" and changed
        recoveries = self.bridge.metrics["g4_recoveries"]
        self.bridge.finish_primitive(
            kind, path.arm, path.target_xy, visual_change=changed, success=success
        )
        self.stats["inferences"][-1]["previous_effect_verified"] = success
        self.active = None
        return self.bridge.metrics["g4_recoveries"] > recoveries

    def _plan(self, state: np.ndarray) -> None:
        assert self.home is not None
        history, history_images = self.bridge.context()
        images = encode_views(self.views)
        ee = ",".join(f"{v:.3f}" for v in state)
        prompt = (
            f"Instruction: {self.instruction}\n"
            f"EE left then right xyz,wxyz,g: {ee}\n"
            f"History:\n{history}\n{self.feedback}\n"
        )
        result = self.planner.plan(prompt, history_images, images)
        self.stats["vlm_calls"] += 1
        self.stats["vlm_responses"] += result.error != "transport"
        self.stats["transport_errors"] += result.error == "transport"
        self.stats["images_attempted_count"] += 3 + len(history_images)
        self.stats["images_sent_count"] += result.images
        self.stats["prompt_tokens"] += result.prompt_tokens or 0
        self.stats["completion_tokens"] += result.completion_tokens or 0
        self.stats["latency_ms"].append(result.latency_ms)
        info: dict[str, Any] = dict(
            elapsed_s=time.monotonic() - self.started,
            latency_ms=result.latency_ms,
            error=result.error,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            images_sent_count=result.images,
            current_images=3,
            history_images=len(history_images),
        )
        self.stats["inferences"].append(info)
        plan = result.decision
        thumbnails = [history_view(image) for image in images]
        if plan is None:
            self.stats["parse_errors" if result.error == "schema" else "inference_errors"] += 1
            self.feedback = "Retry with a single valid JSON primitive and its required fields."
            return
        info["decision"] = plan.model_dump(exclude_none=True)
        local_repair = self._assess(plan)
        if local_repair:
            self.feedback = "A local repair was requested. Inspect the failure and ledger."
            self.bridge.remember(self.feedback, thumbnails, accepted=False)
            return
        try:
            path = trajectory(plan, state, self.home)
        except ValueError:
            self.stats["geometry_errors"] += 1
            self.feedback = "Point cannot be projected. Re-locate in the current head image."
            return
        kind = plan.primitive
        if not self.bridge.allow_primitive(kind, path.arm, path.target_xy):
            self.stats["middleware_holds"] += 1
            self.feedback = "A protected or exhausted action was requested. Re-plan."
            self.bridge.remember(
                f"{plan.model_dump_json()} rejected. {self.feedback}", thumbnails, accepted=False
            )
            return
        self.feedback = ""
        self.bridge.remember(f"Issued {plan.model_dump_json(exclude_none=True)}", thumbnails)
        self.active = Active(plan, path, self.views["cam_head"].copy())
        self.done = kind == "DONE"

    def get_action(self) -> list[dict[str, np.ndarray]]:
        state = self.state
        if not self.running or state is None:
            raise RuntimeError("reset and observation required before action")
        if self._feedback():
            commands = self.bridge.retreat(state)
            kind = "G3_RETREAT"
        else:
            if not self.done and (self.active is None or not self.active.path.waypoints):
                self._plan(state)
            if self.active is not None and self.active.path.waypoints:
                waypoint = self.active.path.waypoints.pop(0)
                commands = interpolate(state, self.active.path.arm, waypoint)
                kind = self.active.plan.primitive
            else:
                kind = "DONE_HOLD" if self.done else "REPLAN_HOLD"
                commands = np.repeat(state[None, :], 16 if self.done else 8, axis=0)
        chunk = self.bridge.condition_chunk(state, commands)
        now = time.monotonic() - self.started
        self.pending = Block(
            chunk,
            state.copy(),
            self.views["cam_head"].copy(),
            self.stats["observed_frames"],
            commands[-1],
        )
        self.stats["blocks"].append(
            dict(
                kind=kind,
                first_frame=self.stats["action_frames_submitted"],
                start_elapsed_s=now,
                frames_submitted=len(chunk),
                begin_measured=state.tolist(),
                first_command=chunk[0].tolist(),
                last_command=chunk[-1].tolist(),
            )
        )
        self.stats["action_frames_submitted"] += len(chunk)
        self._snapshot()
        return [action_dict(frame) for frame in chunk]

    def finish(self, *, status: str = "ended") -> None:
        if not self.running:
            return
        if self.state is not None:
            if self.pending and self.stats["observed_frames"] > self.pending.observations:
                self._feedback()
            self.stats["status"] = status
            self._snapshot()
        self.running = False

    def on_trial_end(self) -> None:
        self.finish()
