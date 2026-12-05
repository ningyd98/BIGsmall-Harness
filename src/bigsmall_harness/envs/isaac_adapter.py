"""Cross-backend NVIDIA Isaac Sim 6.0 standalone adapter with 16 GB GPU VRAM guard (M3)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from bigsmall_harness.core.clock import SIM_EPOCH_UTC
from bigsmall_harness.devtools.env_manager import probe_gpu
from bigsmall_harness.envs.base import EnvAdapter, OfflineEvaluation
from bigsmall_harness.schemas import (
    ActionPayload,
    BenchmarkManifestV1,
    BenchmarkTaskSpec,
    CapabilitiesSpec,
    ObservationPayload,
    ResourceSpec,
    StepFeedback,
)


class IsaacFrankaAdapter(EnvAdapter):
    """Wraps sibling BIGsmall Isaac Sim 6.0 standalone app with explicit VRAM conflict guard."""

    def __init__(
        self,
        *,
        bigsmall_root: str | None = None,
        physics_steps: int = 24,
        vram_guard_mib: int = 4500,
    ) -> None:
        default_sibling = Path(__file__).resolve().parents[4] / "BIGsmall"
        self._bigsmall_root = Path(
            bigsmall_root or os.environ.get("BIGSMALL_SIBLING_ROOT") or str(default_sibling)
        ).resolve()
        self._physics_steps = physics_steps
        self._vram_guard_mib = vram_guard_mib
        self._episode_id = "uninitialized"
        self._task_id = "isaac_franka_smoke"
        self._seed = 0
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._last_payload: dict[str, Any] = {}
        self._ok = False

    def manifest(self) -> BenchmarkManifestV1:
        return BenchmarkManifestV1(
            benchmark="isaac_franka",
            benchmark_version="6.0.0",
            adapter_version="1.0.0",
            transport="inprocess",
            runtime_profile="isaac_sim",
            clock_domain="SIM_TIME_V1",
            safety_profile="default",
            resources=ResourceSpec(gpus=1, cpus=4.0, memory_mb=8192, startup_timeout_s=120.0),
            capabilities=CapabilitiesSpec(
                action_schema={"type": "object", "properties": {"kind": {"type": "string"}}},
                observation_channels=("proprio", "rgb"),
                supported_action_kinds=("skill", "eef_pose", "hold", "observe", "stop"),
            ),
            tasks=(
                BenchmarkTaskSpec(
                    task_id="isaac_franka_smoke",
                    seeds=(0,),
                    instruction="Execute Isaac Sim 6.0 headless Franka cross-backend verification.",
                    max_steps=6,
                ),
            ),
        )

    def _isaac_python(self) -> Path:
        return self._bigsmall_root / "cache" / "isaac-sim-6.0" / "bin" / "python"

    def check_vram_guard(self) -> tuple[bool, str]:
        gpu = probe_gpu(self._bigsmall_root)
        if not gpu.available:
            return False, f"NVIDIA GPU unavailable: {gpu.raw_output}"
        if gpu.memory_used_mib is not None and gpu.memory_used_mib > self._vram_guard_mib:
            return (
                False,
                f"VRAM guard ({gpu.memory_used_mib} MiB > {self._vram_guard_mib} MiB); "
                "stop Ollama/local VLM before launching Isaac Sim 6.0",
            )
        return True, f"GPU ready: {gpu.name} ({gpu.memory_free_mib} MiB free)"

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        self._task_id = task_id
        self._seed = seed
        self._episode_id = episode_id
        self._step_index = 0
        self._sim_time_s = 0.0
        self._wall_t0 = time.monotonic()
        self._last_payload = {}
        self._ok = False
        return self.observe()

    def observe(self) -> ObservationPayload:
        ctx = hashlib.sha256(
            f"{self._episode_id}:{self._step_index}:{self._ok}".encode()
        ).hexdigest()[:16]
        return ObservationPayload(
            observation_id=f"{self._episode_id}-obs-{self._step_index:04d}",
            episode_id=self._episode_id,
            step_index=self._step_index,
            sim_time_s=round(self._sim_time_s, 6),
            wall_time_s=round(time.monotonic() - self._wall_t0, 6),
            clock_domain="SIM_TIME_V1",
            captured_at=SIM_EPOCH_UTC + timedelta(seconds=self._sim_time_s),
            context_hash=ctx,
            calibration_version="isaac-6.0-franka-v1",
            available_sensors=("proprio", "overhead_rgbd"),
            tcp_pose=(0.35, 0.0, 0.45, 0.0, 0.0, 0.0),
            gripper_open=True,
            estop_engaged=False,
            active_effects={"isaac_step_verified": self._ok},
            metadata={
                "backend": "ISAAC_SIM_6_0",
                "status": self._last_payload.get("status", "IDLE"),
            },
        )

    def hold(self, duration_s: float) -> StepFeedback:
        self._sim_time_s += max(0.0, float(duration_s))
        self._step_index += 1
        obs = self.observe()
        return StepFeedback(
            accepted=True,
            done=False,
            message=f"isaac held {duration_s:.3f}s",
            physics_steps=0,
            sim_time_s=obs.sim_time_s,
            observation=obs,
        )

    def step(self, action: ActionPayload) -> StepFeedback:
        self._step_index += 1
        if action.kind == "hold":
            return self.hold(action.hold_duration_s or 0.1)
        if action.kind in {"observe", "stop"}:
            obs = self.observe()
            return StepFeedback(
                accepted=True,
                done=(action.kind == "stop"),
                message=action.kind,
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        vram_ok, vram_msg = self.check_vram_guard()
        if not vram_ok:
            obs = self.observe()
            return StepFeedback(
                accepted=False,
                done=True,
                error_code="GPU_VRAM_CONFLICT",
                message=vram_msg,
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        py = self._isaac_python()
        app = self._bigsmall_root / "scripts" / "phase9" / "isaac_standalone_app.py"
        if not py.is_file() or not app.is_file():
            obs = self.observe()
            return StepFeedback(
                accepted=False,
                done=True,
                error_code="ISAAC_RUNTIME_MISSING",
                message=f"missing Isaac Sim binary or app: {py}",
                physics_steps=0,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )

        with tempfile.TemporaryDirectory(prefix="bigsmall-isaac-smoke-") as tmp:
            out_dir = Path(tmp) / "isaac"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(self._bigsmall_root / "src")
            eula = self._bigsmall_root / "cache" / "eula-consent.env"
            if eula.is_file():
                for line in eula.read_text(encoding="utf-8").splitlines():
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.split("=", 1)
                        env[k.replace("export ", "").strip()] = v.strip().strip('"').strip("'")
            proc = subprocess.run(
                [
                    str(py),
                    str(app),
                    "--headless",
                    "--smoke",
                    "--physics-steps",
                    str(self._physics_steps),
                    "--output",
                    str(out_dir),
                ],
                cwd=self._bigsmall_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=180.0,
                check=False,
            )
            payload: dict[str, Any] = {"exit_code": proc.returncode}
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        payload = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            self._last_payload = payload
            self._ok = proc.returncode == 0 and (
                bool(payload.get("validation_claimed"))
                or payload.get("status") in {"ISAAC_SMOKE_VALIDATED", "PASS", "OK", "READY"}
            )
            sim_t = payload.get(
                "simulation_time", payload.get("sim_time_s", self._physics_steps / 60.0)
            )
            self._sim_time_s += float(sim_t)

        obs = self.observe()
        return StepFeedback(
            accepted=self._ok,
            done=self._ok,
            error_code=None if self._ok else "ISAAC_SMOKE_FAILED",
            message=f"isaac_smoke:{self._last_payload.get('status', 'UNKNOWN')}",
            physics_steps=self._physics_steps if self._ok else 0,
            sim_time_s=obs.sim_time_s,
            observation=obs,
            details=self._last_payload,
        )

    def evaluate_offline(self) -> OfflineEvaluation:
        return OfflineEvaluation(
            physical_success=self._ok,
            score=1.0 if self._ok else 0.0,
            safety_violation=False,
            failure_reason=None if self._ok else "ISAAC_SMOKE_NOT_VERIFIED",
            native_metrics={
                "backend": "ISAAC_SIM_6_0",
                "sim_time_s": round(self._sim_time_s, 5),
                "payload": self._last_payload,
            },
        )
