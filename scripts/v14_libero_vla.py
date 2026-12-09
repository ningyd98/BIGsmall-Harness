#!/usr/bin/env python3
"""Run SmolVLA-LIBERO over the real LIBERO subprocess adapter."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

from bigsmall_harness.devtools import resolve_worker_launch
from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies.base import FastPolicy, PolicyStepOutput
from bigsmall_harness.protocols import SubprocessBenchmarkHost
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.skills.vla_backend import VLASkillBackend

VLA_URL = "http://127.0.0.1:18766"


def state8(observation: ObservationPayload) -> list[float]:
    proprio = dict(observation.metadata.get("vla_proprio") or {})
    pos = [float(v) for v in proprio.get("eef_pos_m", observation.tcp_pose[:3])]
    quat = [float(v) for v in proprio.get("eef_quat", [1.0, 0.0, 0.0, 0.0])]
    try:
        from scipy.spatial.transform import Rotation

        if os.environ.get("VLA_QUAT_WXYZ") == "1" and len(quat) == 4:
            quat = [quat[1], quat[2], quat[3], quat[0]]
        rot = Rotation.from_quat(quat).as_rotvec().tolist()
    except Exception:
        rot = [0.0, 0.0, 0.0]
    fingers = [float(v) for v in proprio.get("finger_positions_m", [0.04, -0.04])]
    return pos + rot + fingers


def images(observation: ObservationPayload) -> list[str]:
    raw = [camera.rgb_png_base64 for camera in observation.cameras if camera.rgb_png_base64]
    if os.environ.get("VLA_SWAP") == "1":
        raw = list(reversed(raw))
    if os.environ.get("VLA_FLIP") == "1" or os.environ.get("VLA_FLIP_H") == "1":
        import base64
        import io

        from PIL import Image

        flipped = []
        for item in raw:
            image = Image.open(io.BytesIO(base64.b64decode(item)))
            if os.environ.get("VLA_FLIP_H") == "1":
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            else:
                image = image.rotate(180)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            flipped.append(base64.b64encode(buffer.getvalue()).decode())
        return flipped
    return raw


class SmolVLAFastPolicy(FastPolicy):
    def __init__(self) -> None:
        self.client = httpx.Client(timeout=120.0)

    def predict(self, request):  # type: ignore[no-untyped-def]
        payload = {
            "images": images(request.observation),
            "state": state8(request.observation),
            "task": request.task_text,
        }
        response = self.client.post(f"{VLA_URL}/predict", json=payload)
        response.raise_for_status()
        raw = response.json()["actions"]
        actions = tuple(
            ActionPayload(
                action_id=f"vla-{index}",
                kind="action_chunk",
                chunk=({"raw_action": [float(v) for v in row], "repeats": 1},),
            )
            for index, row in enumerate(raw[:8])
        )
        return PolicyStepOutput(action_chunk=actions, confidence=0.9)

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


def run(mode: str, tasks: int, seed: int) -> dict[str, object]:
    py_exe, extra_env = resolve_worker_launch("libero")
    policy = SmolVLAFastPolicy()
    backend = VLASkillBackend(policy, mode="hybrid_vla_bigsmall")
    rows = []
    with SubprocessBenchmarkHost(
        "bigsmall_harness.envs.libero_adapter:LiberoBenchmarkAdapter",
        adapter_kwargs={"suite": "libero_spatial", "camera_size": 360, "max_tasks": tasks},
        python_executable=py_exe,
        extra_env=extra_env,
        startup_timeout_s=120.0,
    ) as client:
        manifest = client.manifest()
        instructions = {
            task.task_id: task.instruction for task in manifest.tasks
        }
        for task_index in range(tasks):
            task_id = f"libero_spatial:{task_index}"
            episode = f"vla-{mode}-{task_index}-{seed}"
            task_text = instructions.get(task_id, "complete the LIBERO task")
            observation = client.start_episode(task_id=task_id, seed=seed, episode_id=episode)
            blocked = 0
            steps = 0
            started = time.monotonic()
            for _ in range(30):
                if mode == "raw_vla_openloop":
                    actions = list(SmolVLAFastPolicy.predict(policy, type("R", (), {
                        "observation": observation,
                        "task_text": task_text,
                    })()).action_chunk)
                else:
                    result = backend.evaluate(
                        observation=observation,
                        world_state=world(observation),
                        task_text=task_text,
                    )
                    actions = list(result.accepted_actions)
                    blocked += int(not result.accepted_actions)
                if not actions:
                    break
                for action in actions[:8]:
                    feedback = client.step(episode, action)
                    steps += 1
                    if feedback.observation is not None:
                        observation = feedback.observation
                    if feedback.done:
                        break
                if feedback.done:
                    break
            evaluation = client.stop_episode(episode)
            rows.append(
                {
                    "task_id": task_id,
                    "mode": mode,
                    "seed": seed,
                    "physical_success": evaluation.physical_success,
                    "failure_reason": evaluation.failure_reason,
                    "steps": steps,
                    "blocked_steps": blocked,
                    "sim_time_s": evaluation.native_metrics.get("sim_time_s"),
                    "safety_violation": evaluation.safety_violation,
                    "wall_s": round(time.monotonic() - started, 2),
                }
            )
    policy.close()
    out = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "v14"
        / f"libero_vla_{mode}_{tasks}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": mode,
        "tasks": tasks,
        "seed": seed,
        "successes": sum(1 for row in rows if row["physical_success"]),
        "cases": rows,
    }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("raw_vla_openloop", "hybrid_vla_bigsmall"), required=True
    )
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.mode, args.tasks, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
