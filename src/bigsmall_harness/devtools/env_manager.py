"""Declarative runtime inventory, multi-profile worker resolver, and cross-platform doctor."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ProbeStatus = Literal["PASS", "WARN", "BLOCKED", "FAIL", "SKIPPED"]


class ProbeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    args: tuple[str, ...] = ()


class RuntimeProfileSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    python_rel: str | None = None
    extra_pythonpath_rel: str | None = None
    mamba_exe_rel: str | None = None
    mamba_root_rel: str | None = None
    conda_env: str | None = None
    binary_candidates: tuple[str, ...] = ()
    endpoint: str | None = None
    platforms: tuple[str, ...] = ("linux", "darwin")
    optional: bool = False
    requires_gpu: bool = False
    conflicts_with: tuple[str, ...] = ()
    recommended_edge_models: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    probes: tuple[ProbeSpec, ...] = ()


class SafetyBoundarySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runtime_profile: Literal["simulation"] = "simulation"
    real_motion_dispatch_enabled: Literal[False] = False
    hardware_execution_gate: Literal["LOCKED"] = "LOCKED"
    sim_time_allowed_on_real_robot: Literal[False] = False


class GpuPolicySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    vram_guard_enabled: bool = True
    exclusive_profiles: tuple[str, ...] = ()
    coexisting_profiles: tuple[str, ...] = ()


class RuntimesManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    project: str = Field(min_length=1)
    sibling_bigsmall_rel: str = "../BIGsmall"
    safety_boundary: SafetyBoundarySpec = Field(default_factory=SafetyBoundarySpec)
    gpu_policy: GpuPolicySpec = Field(default_factory=GpuPolicySpec)
    runtimes: dict[str, RuntimeProfileSpec] = Field(default_factory=dict)


@dataclass(frozen=True)
class ProbeResult:
    name: str
    status: ProbeStatus
    detail: str
    command: tuple[str, ...] = ()
    exit_code: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    name: str | None = None
    memory_total_mib: int | None = None
    memory_used_mib: int | None = None
    memory_free_mib: int | None = None
    raw_output: str = ""


@dataclass(frozen=True)
class DoctorReport:
    generated_at: str
    repo_root: str
    platform: str
    safety_boundary_ok: bool
    disk_free_gb: float
    gpu: GpuSnapshot
    checks: tuple[ProbeResult, ...]
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.safety_boundary_ok and not any(c.status == "FAIL" for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.ok
        return payload


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_runtimes_manifest(
    repo_root: Path | None = None, manifest_path: Path | None = None
) -> RuntimesManifest:
    root = (repo_root or default_repo_root()).resolve()
    target = manifest_path or (root / "configs" / "runtimes.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return RuntimesManifest.model_validate(raw)


def _run_probe(
    command: list[str],
    *,
    cwd: Path,
    timeout_s: float = 20.0,
    extra_env: dict[str, str] | None = None,
) -> tuple[int | None, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode, combined[-1500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)


def _resolve_candidate(repo_root: Path, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_absolute():
            local = (repo_root / candidate).resolve()
            if local.is_file() and os.access(local, os.X_OK):
                return str(local)
        elif path.is_file() and os.access(path, os.X_OK):
            return str(path)
        found = shutil.which(candidate)
        if found:
            return found
    return None


def probe_gpu(repo_root: Path) -> GpuSnapshot:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return GpuSnapshot(available=False, raw_output="nvidia-smi not found")
    code, out = _run_probe(
        [
            nvidia_smi,
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        cwd=repo_root,
        timeout_s=10.0,
    )
    if code != 0 or not out:
        return GpuSnapshot(available=False, raw_output=out)
    parts = [part.strip() for part in out.splitlines()[0].split(",")]
    if len(parts) < 4:
        return GpuSnapshot(available=True, name=parts[0], raw_output=out)
    try:
        return GpuSnapshot(
            available=True,
            name=parts[0],
            memory_total_mib=int(float(parts[1])),
            memory_used_mib=int(float(parts[2])),
            memory_free_mib=int(float(parts[3])),
            raw_output=out,
        )
    except ValueError:
        return GpuSnapshot(available=True, name=parts[0], raw_output=out)


def resolve_worker_launch(
    profile_name: str,
    *,
    repo_root: Path | None = None,
    manifest: RuntimesManifest | None = None,
) -> tuple[str, dict[str, str]]:
    """Resolve (python_executable, extra_env) for launching an isolated SubprocessBenchmarkHost."""
    root = (repo_root or default_repo_root()).resolve()
    loaded = manifest or load_runtimes_manifest(root)
    exports, _ = render_profile_exports(profile_name, repo_root=root, manifest=loaded)
    py_exe = exports.get("BIGSMALL_PROFILE_PYTHON") or sys.executable
    return py_exe, exports


def render_profile_exports(
    profile_name: str,
    *,
    repo_root: Path | None = None,
    manifest: RuntimesManifest | None = None,
    gpu_override: GpuSnapshot | None = None,
) -> tuple[dict[str, str], tuple[str, ...]]:
    root = (repo_root or default_repo_root()).resolve()
    loaded = manifest or load_runtimes_manifest(root)
    if profile_name not in loaded.runtimes:
        available = ", ".join(sorted(loaded.runtimes))
        raise KeyError(f"unknown runtime profile {profile_name!r}; expected one of: {available}")

    spec = loaded.runtimes[profile_name]
    py_paths: list[str] = [str(root / "src")]
    if spec.extra_pythonpath_rel:
        py_paths.append(str((root / spec.extra_pythonpath_rel).resolve()))
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        py_paths.append(existing)

    env_vars: dict[str, str] = {
        "BIGSMALL_HARNESS_ROOT": str(root),
        "BIGSMALL_HARNESS_PROFILE": profile_name,
        "BIGSMALL_SIBLING_ROOT": str((root / loaded.sibling_bigsmall_rel).resolve()),
        "RUNTIME_PROFILE": loaded.safety_boundary.runtime_profile,
        "REAL_MOTION_DISPATCH_ENABLED": "false",
        "PYTHONPATH": ":".join(py_paths),
    }
    env_vars.update(spec.env)
    if sys.platform == "darwin" and env_vars.get("MUJOCO_GL") == "egl":
        env_vars["MUJOCO_GL"] = "glfw"
    if spec.python_rel:
        py_path = Path(os.path.normpath(root / spec.python_rel))
        env_vars["BIGSMALL_PROFILE_PYTHON"] = str(py_path)
        if profile_name == "isaac_sim":
            env_vars["ISAAC_SIM_ROOT"] = str(py_path.parent.parent)
    if spec.mamba_exe_rel and spec.conda_env:
        env_vars["BIGSMALL_MAMBA_EXE"] = str((root / spec.mamba_exe_rel).resolve())
        env_vars["BIGSMALL_CONDA_ENV"] = spec.conda_env
        if spec.mamba_root_rel:
            env_vars["MAMBA_ROOT_PREFIX"] = str((root / spec.mamba_root_rel).resolve())

    warnings: list[str] = []
    if (
        loaded.gpu_policy.vram_guard_enabled
        and profile_name in loaded.gpu_policy.exclusive_profiles
    ):
        gpu = gpu_override if gpu_override is not None else probe_gpu(root)
        if gpu.available and gpu.memory_used_mib is not None and gpu.memory_used_mib > 3500:
            conflicts = ", ".join(spec.conflicts_with) or "ollama_local"
            warnings.append(
                f"GPU currently uses {gpu.memory_used_mib} MiB; stop conflicting profiles "
                f"({conflicts}) before launching {profile_name}"
            )
    return env_vars, tuple(warnings)


def format_shell_exports(env_vars: dict[str, str]) -> str:
    return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(env_vars.items()))


class EnvDoctor:
    def __init__(
        self,
        repo_root: Path | None = None,
        manifest: RuntimesManifest | None = None,
    ) -> None:
        self._root = (repo_root or default_repo_root()).resolve()
        self._manifest = manifest or load_runtimes_manifest(self._root)

    def run(self, *, skip_subprocess_probes: bool = False) -> DoctorReport:
        current_platform = "darwin" if sys.platform == "darwin" else "linux"
        checks: list[ProbeResult] = []
        warnings: list[str] = []

        usage = shutil.disk_usage(self._root)
        disk_free_gb = round(usage.free / (1024**3), 2)
        checks.append(
            ProbeResult(
                name="disk_space",
                status="PASS" if disk_free_gb >= 30.0 else "WARN",
                detail=f"{disk_free_gb:.2f} GiB free on {self._root}",
                metadata={"free_gb": disk_free_gb},
            )
        )
        if disk_free_gb < 30.0:
            warnings.append(f"Low disk space ({disk_free_gb:.2f} GiB < 30 GiB guard)")

        gpu = (
            GpuSnapshot(available=False, raw_output="skipped")
            if skip_subprocess_probes
            else probe_gpu(self._root)
        )
        checks.append(
            ProbeResult(
                name="gpu",
                status="PASS" if gpu.available else "WARN",
                detail=(
                    f"{gpu.name} ({gpu.memory_free_mib}/{gpu.memory_total_mib} MiB free)"
                    if gpu.available
                    else gpu.raw_output
                ),
            )
        )

        for name, spec in self._manifest.runtimes.items():
            checks.append(
                self._probe_runtime(
                    name,
                    spec,
                    current_platform=current_platform,
                    skip_subprocess_probes=skip_subprocess_probes,
                )
            )

        real_flag = os.environ.get("REAL_MOTION_DISPATCH_ENABLED", "false").lower()
        safety_ok = (
            self._manifest.safety_boundary.hardware_execution_gate == "LOCKED"
            and real_flag != "true"
        )
        checks.append(
            ProbeResult(
                name="safety_boundary",
                status="PASS" if safety_ok else "FAIL",
                detail=(
                    "simulation profile locked; hardware execution gate LOCKED"
                    if safety_ok
                    else f"REAL_MOTION_DISPATCH_ENABLED={real_flag!r} violates simulation boundary"
                ),
            )
        )

        return DoctorReport(
            generated_at=datetime.now(UTC).isoformat(),
            repo_root=str(self._root),
            platform=f"{platform.system()}-{platform.machine()}",
            safety_boundary_ok=safety_ok,
            disk_free_gb=disk_free_gb,
            gpu=gpu,
            checks=tuple(checks),
            warnings=tuple(warnings),
        )

    def _probe_runtime(
        self,
        name: str,
        spec: RuntimeProfileSpec,
        *,
        current_platform: str,
        skip_subprocess_probes: bool,
    ) -> ProbeResult:
        if current_platform not in spec.platforms:
            return ProbeResult(
                name=f"runtime:{name}",
                status="SKIPPED",
                detail=f"unsupported on {current_platform}",
            )
        missing_status: ProbeStatus = "BLOCKED" if spec.optional else "FAIL"

        if spec.python_rel:
            py_path = Path(os.path.normpath(self._root / spec.python_rel))
            if not py_path.exists():
                return ProbeResult(
                    name=f"runtime:{name}",
                    status=missing_status,
                    detail=f"missing python runtime: {py_path}",
                )
            if skip_subprocess_probes or not spec.probes:
                return ProbeResult(
                    name=f"runtime:{name}",
                    status="PASS",
                    detail=f"python present at {py_path}",
                    metadata={"python": str(py_path)},
                )
            probe_env, _ = render_profile_exports(
                name, repo_root=self._root, manifest=self._manifest, gpu_override=GpuSnapshot(False)
            )
            details: dict[str, str] = {}
            for item in spec.probes:
                code, out = _run_probe(
                    [str(py_path), *item.args], cwd=self._root, extra_env=probe_env
                )
                if code != 0:
                    return ProbeResult(
                        name=f"runtime:{name}",
                        status=missing_status,
                        detail=f"probe {item.name} failed: {out}",
                        command=(str(py_path), *item.args),
                        exit_code=code,
                    )
                details[item.name] = out.splitlines()[-1] if out else "ok"
            return ProbeResult(
                name=f"runtime:{name}",
                status="PASS",
                detail=", ".join(f"{k}={v}" for k, v in details.items()),
                metadata={"python": str(py_path), "probes": details},
            )

        if spec.mamba_exe_rel and spec.conda_env:
            mamba = (self._root / spec.mamba_exe_rel).resolve()
            if not mamba.is_file():
                return ProbeResult(
                    name=f"runtime:{name}",
                    status=missing_status,
                    detail=f"missing micromamba executable: {mamba}",
                )
            if skip_subprocess_probes:
                return ProbeResult(
                    name=f"runtime:{name}",
                    status="PASS",
                    detail=f"micromamba present ({spec.conda_env})",
                )
            extra: dict[str, str] = {}
            if spec.mamba_root_rel:
                extra["MAMBA_ROOT_PREFIX"] = str((self._root / spec.mamba_root_rel).resolve())
            cmd = [str(mamba), "run", "-n", spec.conda_env, "ros2", "--help"]
            code, out = _run_probe(cmd, cwd=self._root, extra_env=extra)
            return ProbeResult(
                name=f"runtime:{name}",
                status="PASS" if code == 0 else missing_status,
                detail=f"conda_env={spec.conda_env}" if code == 0 else out,
                command=tuple(cmd),
                exit_code=code,
            )

        if spec.binary_candidates:
            binary = _resolve_candidate(self._root, spec.binary_candidates)
            if not binary:
                return ProbeResult(
                    name=f"runtime:{name}",
                    status=missing_status,
                    detail=f"binary not found in {spec.binary_candidates}",
                )
            if skip_subprocess_probes:
                return ProbeResult(
                    name=f"runtime:{name}",
                    status="PASS",
                    detail=f"binary present at {binary}",
                )
            if name == "ollama_local":
                code, out = _run_probe([binary, "list"], cwd=self._root)
                models = (
                    [line.split()[0] for line in out.splitlines()[1:] if line.strip()]
                    if code == 0
                    else []
                )
                return ProbeResult(
                    name=f"runtime:{name}",
                    status="PASS" if code == 0 else "WARN",
                    detail=(
                        f"{len(models)} models loaded ({', '.join(models[:4])})"
                        if code == 0
                        else "ollama daemon unavailable"
                    ),
                    metadata={"binary": binary, "models": models},
                )
            code, out = _run_probe([binary, "--version"], cwd=self._root)
            return ProbeResult(
                name=f"runtime:{name}",
                status="PASS" if code == 0 else missing_status,
                detail=out.splitlines()[0] if out else binary,
                exit_code=code,
            )

        return ProbeResult(name=f"runtime:{name}", status="WARN", detail="no probe configured")
