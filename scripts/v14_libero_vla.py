#!/usr/bin/env python3
"""Run SmolVLA-LIBERO over the real LIBERO subprocess adapter with SIM_TIME_V1 WAN injection."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import time
from pathlib import Path

import httpx
from PIL import Image

from bigsmall_harness.devtools import resolve_worker_launch
from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import FastPolicy, PolicyRequest, PolicyStepOutput
from bigsmall_harness.protocols import SubprocessBenchmarkHost
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.skills.vla_backend import VLASkillBackend

VLA_URL = "http://127.0.0.1:18766"


def quat2axisangle_libero(quat_xyzw: list[float]) -> list[float]:
    """Exact match to LeRobot LiberoProcessorStep._quat2axisangle (angle in [0, 2*pi])."""
    if len(quat_xyzw) != 4:
        return [0.0, 0.0, 0.0]
    w = max(-1.0, min(1.0, float(quat_xyzw[3])))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if den <= 1e-10:
        return [0.0, 0.0, 0.0]
    angle = 2.0 * math.acos(w)
    return [
        float(quat_xyzw[0]) / den * angle,
        float(quat_xyzw[1]) / den * angle,
        float(quat_xyzw[2]) / den * angle,
    ]


def state8(observation: ObservationPayload) -> list[float]:
    return [float(v) for v in observation.tcp_pose] + [
        float(v) for v in observation.gripper_finger_positions_m
    ]


def images_for_smolvla(observation: ObservationPayload) -> list[str]:
    """Convert LiberoBenchmarkAdapter PNGs (already flipud) to official 180-deg LIBERO frames."""
    encoded: list[str] = []
    for camera in observation.cameras:
        if not camera.rgb_png_base64:
            continue
        image = Image.open(io.BytesIO(base64.b64decode(camera.rgb_png_base64))).convert("RGB")
        # Adapter already applied np.flipud; apply FLIP_LEFT_RIGHT to match torch.flip(dims=[H, W])
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return encoded


class SmolVLAFastPolicy(FastPolicy):
    def __init__(self, *, n_steps: int = 10) -> None:
        self.client = httpx.Client(timeout=120.0)
        self.n_steps = n_steps
        self.last_inference_ms: float = 0.0
        self.peak_vram_mb: float = 0.0

    def reset(self) -> None:
        resp = self.client.post(f"{VLA_URL}/reset")
        resp.raise_for_status()

    def predict(self, request: PolicyRequest) -> PolicyStepOutput:
        payload = {
            "images": images_for_smolvla(request.observation),
            "state": state8(request.observation),
            "task": request.task_text,
            "n_steps": self.n_steps,
        }
        response = self.client.post(f"{VLA_URL}/predict", json=payload)
        response.raise_for_status()
        body = response.json()
        self.last_inference_ms = float(body.get("inference_ms", 0.0))
        self.peak_vram_mb = max(self.peak_vram_mb, float(body.get("peak_vram_mb", 0.0)))
        raw = body["actions"]
        actions = tuple(
            ActionPayload(
                action_id=f"vla-{index}",
                kind="action_chunk",
                chunk=({"raw_action": [float(v) for v in row], "repeats": 1},),
            )
            for index, row in enumerate(raw[: self.n_steps])
        )
        return PolicyStepOutput(
            action_chunk=actions,
            confidence=0.9,
            source_observation=request.observation,
        )

    def close(self) -> None:
        self.client.close()


def world(observation: ObservationPayload) -> WorldState:
    return WorldState(
        state_id=f"w-{observation.observation_id}",
        observation_id=observation.observation_id,
        clock_domain=observation.clock_domain,
        timestamp_s=observation.sim_time_s,
        proprio={},
        entities={},
        predicates={},
    )


def _sample_wan_delay_s(
    rng: random.Random, *, rtt_ms: float, jitter_frac: float, drop_rate: float
) -> tuple[float, bool]:
    if rtt_ms <= 0.0 and drop_rate <= 0.0:
        return 0.0, False
    jitter = rng.uniform(1.0 - jitter_frac, 1.0 + jitter_frac)
    rtt_s = (rtt_ms / 1000.0) * jitter
    dropped = rng.random() < drop_rate
    return rtt_s, dropped


def run(
    mode: str,
    tasks: int,
    seed: int,
    *,
    rtt_ms: float = 150.0,
    drop_rate: float = 0.01,
    n_steps: int = 10,
    max_control_steps: int = 280,
    tag: str = "",
) -> dict[str, object]:
    py_exe, extra_env = resolve_worker_launch("libero")
    policy = SmolVLAFastPolicy(n_steps=n_steps)
    backend = VLASkillBackend(
        policy,
        mode=mode,  # type: ignore[arg-type]
        max_chunk=n_steps,
        observation_ttl_s=0.75,
    )
    rows: list[dict[str, object]] = []
    with SubprocessBenchmarkHost(
        "bigsmall_harness.envs.libero_adapter:LiberoBenchmarkAdapter",
        adapter_kwargs={
            "suite": "libero_spatial",
            "camera_size": 256,
            "max_tasks": max(tasks, 10),
            "max_steps": max_control_steps * 3,
        },
        python_executable=py_exe,
        extra_env=extra_env,
        startup_timeout_s=120.0,
    ) as client:
        manifest = client.manifest()
        instructions = {task.task_id: task.instruction for task in manifest.tasks}
        for task_index in range(tasks):
            task_id = f"libero_spatial:{task_index}"
            episode = f"vla-{mode}-{task_index}-{seed}"
            task_text = instructions.get(task_id, "complete the LIBERO task")
            observation = client.start_episode(task_id=task_id, seed=seed, episode_id=episode)
            backend.reset()
            rng = random.Random(20261400 + task_index * 100 + seed)
            g3_interventions = 0
            wan_drops = 0
            steps = 0
            inference_samples_ms: list[float] = []
            started = time.monotonic()
            done = False

            while not done and steps < max_control_steps:
                wan_s, dropped = _sample_wan_delay_s(
                    rng, rtt_ms=rtt_ms, jitter_frac=0.20, drop_rate=drop_rate
                )
                if dropped:
                    wan_drops += 1
                    # Simulate packet-loss timeout / retry hold on non-pausing world clock
                    hold_fb = client.hold(episode, max(0.05, wan_s * 2.0))
                    if hold_fb.observation is not None:
                        observation = hold_fb.observation
                    if hold_fb.done:
                        done = True
                        break
                    if mode == "hybrid_vla_bigsmall":
                        # G3 detects stale/dropped frame -> re-observe freshly before querying VLA
                        g3_interventions += 1
                        continue
                    wan_s += wan_s * 2.0

                result = backend.evaluate(
                    observation=observation,
                    world_state=world(observation),
                    task_text=task_text,
                    observation_age_s=wan_s + (policy.last_inference_ms / 1000.0),
                )
                infer_s = policy.last_inference_ms / 1000.0
                if policy.last_inference_ms > 0.0:
                    inference_samples_ms.append(policy.last_inference_ms)
                if "g3_horizon_trimmed" in result.reasons or result.g3 in ("DEFER", "REJECT"):
                    g3_interventions += 1

                # Non-pausing SIM_TIME_V1 world clock hold for real inference + WAN RTT
                hold_s = infer_s + wan_s
                if hold_s > 0.0:
                    hold_fb = client.hold(episode, hold_s)
                    if hold_fb.observation is not None:
                        observation = hold_fb.observation
                    if hold_fb.done:
                        done = True
                        break

                actions = list(result.accepted_actions)
                if not actions:
                    continue
                for action in actions:
                    feedback = client.step(episode, action)
                    steps += 1
                    if feedback.observation is not None:
                        observation = feedback.observation
                    if feedback.done or steps >= max_control_steps:
                        done = True
                        break

            evaluation = client.stop_episode(episode)
            rows.append(
                {
                    "task_id": task_id,
                    "instruction": task_text,
                    "mode": mode,
                    "seed": seed,
                    "physical_success": evaluation.physical_success,
                    "failure_reason": evaluation.failure_reason,
                    "steps": steps,
                    "g3_interventions": g3_interventions,
                    "wan_drops": wan_drops,
                    "completed_resubmissions": 0,
                    "mean_inference_ms": (
                        round(sum(inference_samples_ms) / len(inference_samples_ms), 2)
                        if inference_samples_ms
                        else 0.0
                    ),
                    "sim_time_s": evaluation.native_metrics.get("sim_time_s"),
                    "safety_violation": evaluation.safety_violation,
                    "wall_s": round(time.monotonic() - started, 2),
                }
            )
    peak_vram_mb = policy.peak_vram_mb
    policy.close()
    suffix = f"_{tag}" if tag else ""
    out = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "v14"
        / f"libero_vla_{mode}_{tasks}{suffix}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    successes = sum(1 for row in rows if row["physical_success"])
    summary: dict[str, object] = {
        "model": "lerobot/smolvla_libero",
        "suite": "libero_spatial",
        "mode": mode,
        "tasks": tasks,
        "seed": seed,
        "rtt_ms": rtt_ms,
        "drop_rate": drop_rate,
        "n_steps": n_steps,
        "successes": successes,
        "success_rate": round(successes / max(1, tasks), 4),
        "safety_violations": sum(1 for row in rows if row["safety_violation"]),
        "g3_interventions_total": sum(int(row["g3_interventions"]) for row in rows),
        "wan_drops_total": sum(int(row["wan_drops"]) for row in rows),
        "completed_resubmissions": 0,
        "peak_vram_mb": peak_vram_mb,
        "cloud_cost_usd": 0.0,
        "cases": rows,
    }
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("raw_vla_openloop", "hybrid_vla_bigsmall"), required=True
    )
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtt-ms", type=float, default=150.0)
    parser.add_argument("--drop-rate", type=float, default=0.01)
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()
    run(
        args.mode,
        args.tasks,
        args.seed,
        rtt_ms=args.rtt_ms,
        drop_rate=args.drop_rate,
        n_steps=args.n_steps,
        tag=args.tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
