"""RoboDojo X-VLA bridge. The inference subprocess sees RGB, EE and language only."""

from __future__ import annotations

import hashlib
import json
import os
import select
import struct
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bigsmall_harness.models.gateway import ModelUnavailableError
from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import (
    FastPolicy,
    PolicyCapabilities,
    PolicyRequest,
    PolicyStepOutput,
)
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.skills.vla_backend import VlaMode, VLASkillBackend

from .actions import KINDS, OFF
from .direct_eef import grasp_xyz
from .middleware_bridge import visual_changed
from .omlx_planner import CAMERAS, _jpeg
from .policy import BigSmallRoboDojoPolicy, Block, Config, action_dict
from .routing import Options, Planner, Signals, route

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_REPO = Path.home() / "文档/ChatGPT/robodojo_eval/RoboDojo"


def read_bytes(fd: int, size: int, deadline: float) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        wait = deadline - time.monotonic()
        if wait <= 0 or not select.select([fd], [], [], wait)[0]:
            raise TimeoutError("isolated policy timeout")
        part = os.read(fd, size - len(chunks))
        if not part:
            raise EOFError("isolated policy exited")
        chunks.extend(part)
    return bytes(chunks)


class RoboDojoVLAFastPolicy(FastPolicy):
    """One observation per request, paired with a short-lived local frame handle."""

    capabilities = PolicyCapabilities(image_input=True, chunk_output=True, predict_timeout_s=90)

    def __init__(self, directory: Path, repo: Path = DEFAULT_REPO) -> None:
        self.directory = directory
        self.repo = repo
        self.proc: subprocess.Popen[bytes] | None = None
        self.packet: tuple[str, np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        self.packet = None
        self.close()

    def attach(self, name: str, views: dict[str, np.ndarray], ee: np.ndarray) -> None:
        images = np.stack([views[c] for c in CAMERAS])
        if images.shape != (3, 480, 640, 3) or images.dtype != np.uint8:
            raise ValueError("expected the three native RGB frames")
        if ee.shape != (16,) or not np.isfinite(ee).all():
            raise ValueError("expected two finite EE poses and apertures")
        self.packet = (name, images, ee.astype("<f4"))

    def _launch(self) -> subprocess.Popen[bytes]:
        if self.proc is None:
            env = {
                k: v
                for k, v in os.environ.items()
                if k in {"HOME", "PATH", "LANG", "LC_ALL", "TMPDIR"}
            }
            env.update(
                PYTHONPATH=str(self.repo),
                CUDA_VISIBLE_DEVICES="0",
                OMP_NUM_THREADS="2",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTHONNOUSERSITE="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            venv = self.repo.parent / "vla_venvs/xvla-v17"
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / "vla-worker.log").open("ab") as log:
                self.proc = subprocess.Popen(
                    [
                        venv / "bin/python",
                        ROOT / "scripts/v17_xvla_worker.py",
                        "--checkpoint",
                        venv / "checkpoint",
                    ],
                    cwd=self.repo,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                )
            (self.directory / "worker-pid.json").write_text(json.dumps(dict(pid=self.proc.pid)))
        return self.proc

    def _exchange(self, text: str, images: np.ndarray, ee: np.ndarray) -> np.ndarray:
        encoded = text.encode("utf8")
        if not 0 < len(encoded) <= 16384:
            raise ValueError("invalid VLA prompt length")
        p = self._launch()
        assert p.stdin is not None and p.stdout is not None
        deadline = time.monotonic() + self.capabilities.predict_timeout_s
        data = memoryview(
            struct.pack("<I", len(encoded)) + encoded + ee.tobytes() + images.tobytes()
        )
        fd = p.stdin.fileno()
        while data:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [fd], [], left)[1]:
                raise TimeoutError("isolated policy input timeout")
            data = data[os.write(fd, data[:4096]) :]
        out = p.stdout.fileno()
        n = struct.unpack("<I", read_bytes(out, 4, deadline))[0]
        if not 0 < n <= 256:
            raise ValueError("invalid VLA response length")
        return np.frombuffer(read_bytes(out, n * 64, deadline), dtype="<f4").reshape(n, 16)

    def predict(self, request: PolicyRequest) -> PolicyStepOutput:
        packet, self.packet = self.packet, None
        obs = request.observation
        if packet is None or packet[0] != obs.observation_id:
            return PolicyStepOutput(error_code="missing_current_frame")
        start = time.monotonic()
        try:
            array = self._exchange(request.task_text, packet[1], packet[2])
        except (OSError, EOFError, ValueError):
            self.close()
            raise
        if not np.isfinite(array).all():
            raise ValueError("nonfinite VLA frame")
        # An action is one atomic bimanual frame, preserving both quaternions.
        actions = tuple(
            ActionPayload(
                action_id=f"{packet[0]}-{i}",
                kind="eef_pose",
                target_pose=tuple(row[:3].tolist()),
                bimanual_targets={a: tuple(row[j : j + 3].tolist()) for a, j in OFF.items()},
                params={"ee": row.tolist()},
            )
            for i, row in enumerate(array)
        )
        return PolicyStepOutput(
            action_chunk=actions,
            source_observation=obs,
            inference_ms=1000 * (time.monotonic() - start),
        )

    def close(self) -> None:
        p, self.proc = self.proc, None
        if not p:
            return
        if p.stdin is not None:
            p.stdin.close()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait(timeout=15)
        finally:
            if p.stdout is not None:
                p.stdout.close()


class VLAOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mode: Literal["edge"]
    vla_mode: VlaMode


class Redirect(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    subgoal: str = Field(min_length=1, max_length=150)
    retract: bool


@dataclass
class Grip:
    origin: np.ndarray
    wrist: np.ndarray
    lifted: bool = False


def detect_stall(history: deque[np.ndarray]) -> str:
    """Use only measured jaw motion. Count idle and reversal loops separately."""
    if len(history) < 4:
        return ""
    path = np.stack(list(history)[-4:])
    travel = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    net = np.linalg.norm(path[-1] - path[0])
    if travel < 0.012:
        return "immobile"
    if travel > 0.075 and net < travel * 0.14:
        return "oscillation"
    return ""


class VLAEpisodePolicy(BigSmallRoboDojoPolicy):
    """Shared final safety envelope. Only hybrid mode can ask for a recovery."""

    def __init__(self, agent_config: str | Path, telemetry_dir: str | Path) -> None:
        opts = VLAOptions.model_validate(yaml.safe_load(Path(agent_config).read_text()))
        self.mode = opts.vla_mode
        self.use_recovery = self.mode == "hybrid_vla_bigsmall"
        self.directory = Path(telemetry_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = Config(
            model="Qwen3.5-9B-MLX-4bit",
            enable_gate=self.use_recovery,
            enable_recovery=self.use_recovery,
            enable_context_compression=True,
            enable_safety_shield=True,
        )
        self.fast = RoboDojoVLAFastPolicy(self.directory)
        self.backend = VLASkillBackend(
            self.fast,
            mode=self.mode,
            max_chunk=256,
            workspace_min=(-0.55, -0.45, 0.745),
            workspace_max=(0.55, 0.45, 1.25),
            max_delta_m=0.025,
        )
        self.running = False

    def reset(self) -> None:
        super().reset()
        self.backend.reset()
        self.local = Planner(
            Options(
                model=self.config.model, mode="edge", max_cloud_calls_per_episode=0, image_width=384
            ),
            self.directory,
        )
        self.samples: deque[np.ndarray] = deque(maxlen=4)
        self.grips: dict[str, Grip] = {}
        self.transitions: list[tuple[str, str, np.ndarray, bool]] = []
        self.goal = ""
        self.remaining = 0
        self.probe_at: np.ndarray | None = None
        self.probe_age = 0
        self.stats.update(
            mode=self.mode,
            cloud_calls=0,
            cloud_cost_nusd=0,
            vla_calls=0,
            vla_latency_ms=[],
            vla_rejections=0,
            stall_events=0,
            recovered_stalls=0,
            reprompts=0,
            bimanual_violations=0,
            progress_events=[],
            backend_committed=0,
        )

    def update_obs(self, obs: dict[str, Any]) -> None:
        super().update_obs(obs)
        assert self.state is not None
        if self.stats["observed_frames"] == 1:
            signature = hashlib.sha256(self.state.round(4).tobytes())
            for c in CAMERAS:
                signature.update(self.views[c].tobytes())
            self.stats["initial_rgb_state_sha256"] = signature.hexdigest()
            self.stats["instruction"] = self.instruction
            self.base_prompt = str(obs["instruction"]).strip()
        for arm, i in OFF.items():
            grip = float(self.state[i + 7])
            xyz = grasp_xyz(self.state[i : i + 7])
            wrist = self.views[f"cam_{arm}_wrist"]
            current = self.grips.get(arm)
            if current is None:
                if grip < 0.78:
                    self.grips[arm] = Grip(xyz, wrist.copy())
                continue
            if grip > 0.91:
                if current.lifted:
                    self.transitions.append(
                        ("Place", arm, xyz, visual_changed(current.wrist, wrist))
                    )
                else:
                    self.transitions.append(("Pick", arm, current.origin, False))
                del self.grips[arm]
            elif (
                not current.lifted
                and 0.002 < grip < 0.86
                and xyz[2] - current.origin[2] > 0.035
                and visual_changed(current.wrist, wrist)
            ):
                self.transitions.append(("Pick", arm, current.origin, True))
                current.lifted = True

    def _intervene(self, trigger: str) -> bool:
        if not self.use_recovery or trigger not in {
            "immobile",
            "oscillation",
            "tracking",
            "transition",
            "failed",
            "duplicate",
            "rejected",
        }:
            raise ValueError("recovery requires an online trigger")
        cfg = self.local.cfg
        info: dict[str, Any] = dict(trigger=trigger, frame=self.stats["observed_frames"] - 1)
        panel = Image.new("RGB", (384, 432))
        for cam, xy, w in zip(
            CAMERAS, [(0, 0), (0, 288), (192, 288)], (384, 192, 192), strict=True
        ):
            panel.paste(Image.fromarray(self.views[cam]).resize((w, 3 * w // 4)), xy)
        prompt = (
            f"Goal: {self.base_prompt}\nTrigger: {trigger}.\n"
            f"Recent effects: {self.stats['progress_events'][-4:]}\n"
            f"EE and apertures: {self.state.round(3) if self.state is not None else ''}"
        )
        try:
            text = self.local.request(
                route(cfg, 0, "plan", self.base_prompt, Signals()),
                "redirect",
                "Head above, left and right wrists below. Give the next short English "
                "visually grounded instruction. Retract only to escape a stall. Only JSON "
                '{"subgoal":"one clear imperative","retract":false}.',
                prompt,
                [_jpeg(panel)],
                Redirect.model_json_schema(),
                info,
            )
            answer = Redirect.model_validate_json(text)
            self.goal = answer.subgoal
            self.remaining = 90
            info["decision"] = answer.model_dump()
            self.stats["reprompts"] += 1
            return answer.retract and trigger != "transition"
        except (ModelUnavailableError, ValidationError) as exc:
            info["error"] = "transport" if isinstance(exc, ModelUnavailableError) else "schema"
            self.stats["transport_errors" if info["error"] == "transport" else "parse_errors"] += 1
            return False
        finally:
            assert not self.local.cloud_http and info["cloud_cost_nusd"] == 0
            self.stats["vlm_calls"] += 1
            self.stats["vlm_responses"] += int(info["error"] != "transport")
            self.stats["images_sent_count"] += 1
            self.stats["inferences"].append(info)
            self.stats["latency_ms"].append(info["latency_ms"])
            for k in ("prompt_tokens", "completion_tokens"):
                self.stats[k] += info.get(k) or 0
            with (self.directory / "routing_trace.jsonl").open("a") as f:
                f.write(json.dumps(info) + "\n")

    def _evaluate(self, state: np.ndarray) -> tuple[np.ndarray, str]:
        n = self.stats["observed_frames"] - 1
        oid = f"{self.episode}-{n}"
        obs = ObservationPayload(
            observation_id=oid,
            episode_id=self.episode,
            step_index=n,
            sim_time_s=n / 25,
            wall_time_s=time.monotonic(),
            context_hash=oid,
            available_sensors=(*CAMERAS, "proprio"),
            gripper_open=bool(state[7] > 0.7),
            tcp_pose=(float(state[0]), float(state[1]), float(state[2]), 0, 0, 0),
        )
        world = WorldState(
            state_id=oid, observation_id=oid, clock_domain=obs.clock_domain, timestamp_s=n / 25
        )
        self.fast.attach(oid, self.views, state)
        prompt = self.goal if self.remaining > 0 else self.base_prompt
        start = time.monotonic()
        output = self.backend.evaluate(observation=obs, world_state=world, task_text=prompt)
        self.stats["vla_calls"] += 1
        self.stats["vla_latency_ms"].append((time.monotonic() - start) * 1000)
        self.stats["backend_committed"] = self.backend.committed_steps
        self.stats["vla_rejections"] += len(output.reasons)
        rows = np.asarray([a.params["ee"] for a in output.accepted_actions])
        if rows.size == 0:
            return np.tile(state, (4, 1)), "rejected"
        outside = np.any(
            (rows[:, [0, 1, 2, 8, 9, 10]].reshape(-1, 2, 3) < [-0.55, -0.45, 0.745])
            | (rows[:, [0, 1, 2, 8, 9, 10]].reshape(-1, 2, 3) > [0.55, 0.45, 1.25]),
            axis=2,
        )
        self.stats["bimanual_violations"] += int(outside.sum())
        if self.use_recovery:
            for arm, i in OFF.items():
                closing = np.flatnonzero(rows[:, i + 7] < 0.70)
                if arm not in self.grips and state[i + 7] > 0.85 and len(closing):
                    index = int(closing[0])
                    xyz = grasp_xyz(rows[index, i : i + 7])
                    if not self.bridge.allow_primitive(
                        KINDS["Pick"], arm, (float(xyz[0]), float(xyz[1]))
                    ):
                        return rows[:index] if index else np.tile(state, (4, 1)), "duplicate"
        return rows, ""

    def _events(self, state: np.ndarray) -> str:
        trigger = "tracking" if self._feedback() else ""
        compact = state[[0, 1, 2, 8, 9, 10]]
        self.samples.append(compact)
        if self.probe_at is not None:
            self.probe_age += 1
            if np.linalg.norm(self.probe_at - compact) > 0.03:
                self.stats["recovered_stalls"] += 1
                self.probe_at = None
            elif self.probe_age >= 2:
                self.probe_at = None
        trigger = trigger or detect_stall(self.samples)
        if trigger:
            self.stats["stall_events"] += 1
            if trigger != "tracking" and self.use_recovery:
                self.bridge.metrics["g3_interventions"] += 1
            self.probe_at = compact
            self.probe_age = 0
            self.samples.clear()
        for action, arm, xyz, changed in self.transitions:
            xy = (float(xyz[0]), float(xyz[1]))
            self.stats["progress_events"].append(
                dict(action=action, arm=arm, xy=xy, corroborated=changed)
            )
            if self.use_recovery:
                self.bridge.finish_primitive(
                    KINDS[action], arm, xy, visual_change=changed, success=changed
                )
            if not changed:
                trigger = trigger or "failed"
            elif action == "Place":
                trigger = trigger or "transition"
        self.transitions.clear()
        return trigger

    def get_action(self) -> list[dict[str, np.ndarray]]:
        state = self.state
        if state is None or not self.running:
            raise RuntimeError("fresh frame required")
        trigger = self._events(state)
        retract = False
        if self.use_recovery and trigger:
            retract = self._intervene(trigger) or trigger == "tracking"
        name = "vla"
        if not retract:
            rows, failure = self._evaluate(state)
            if failure and not trigger and self.use_recovery:
                trigger = failure
                retract = self._intervene(trigger)
            self.remaining -= len(rows)
        if retract:
            name = "retract"
            if trigger == "tracking":
                rows = self.bridge.retreat(state)
            else:
                rows = np.tile(state, (4, 1))
                for i in (2, 10):
                    rows[:, i] += np.arange(1, 5) * 0.008
        chunk = self.bridge.condition_chunk(state, rows)
        self.pending = Block(
            chunk,
            state.copy(),
            self.views["cam_head"].copy(),
            self.stats["observed_frames"],
            rows[-1],
        )
        self.stats["blocks"].append(
            dict(
                kind=name,
                trigger=trigger,
                first_frame=self.stats["observed_frames"] - 1,
                frames_submitted=len(chunk),
                begin_measured=state.tolist(),
                first_command=chunk[0].tolist(),
                last_command=chunk[-1].tolist(),
            )
        )
        self.stats["action_frames_submitted"] += len(chunk)
        self._snapshot()
        return [action_dict(row) for row in chunk]

    def finish(self, *, status: str = "ended") -> None:
        try:
            if self.running and self.pending and self.state is not None:
                self._events(self.state)
            super().finish(status=status)
        finally:
            self.fast.close()
