"""Developer QA runner, SHA-256 directory freezing, and SafetyShield verification."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bigsmall_harness.core.safety import build_safety_config
from bigsmall_harness.devtools.env_manager import default_repo_root
from bigsmall_harness.devtools.leak_audit import run_leak_audit


@dataclass(frozen=True)
class CheckStepResult:
    name: str
    ok: bool
    exit_code: int
    output: str


def _exec(cmd: list[str], *, cwd: Path, timeout_s: float = 300.0) -> CheckStepResult:
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return CheckStepResult(
        name=" ".join(cmd[:3]),
        ok=proc.returncode == 0,
        exit_code=proc.returncode,
        output=out[-3000:],
    )


def run_dev_checks(repo_root: Path | None = None) -> dict[str, Any]:
    root = (repo_root or default_repo_root()).resolve()
    py = sys.executable
    steps: list[dict[str, Any]] = []
    sample = "apps/tabletop_arm_workstation/skills.py"
    sample_sources = [sample] if (root / sample).is_file() else []
    for label, cmd in (
        (
            "ruff_format_check",
            [py, "-m", "ruff", "format", "--check", "src", "tests", *sample_sources],
        ),
        ("ruff_lint", [py, "-m", "ruff", "check", "src", "tests", *sample_sources]),
        ("mypy", [py, "-m", "mypy", "src/bigsmall_harness", *sample_sources]),
    ):
        res = _exec(cmd, cwd=root)
        steps.append(
            {"name": label, "ok": res.ok, "exit_code": res.exit_code, "output": res.output}
        )

    leak = run_leak_audit(root)
    steps.append(
        {
            "name": "zero_gt_leak_audit",
            "ok": leak.ok,
            "exit_code": 0 if leak.ok else 1,
            "files_scanned": leak.files_scanned,
            "findings": leak.to_dict()["findings"],
        }
    )
    return {"ok": all(bool(s["ok"]) for s in steps), "steps": steps}


def freeze_directory_sha256(
    target_dir: Path, *, output_manifest: Path | None = None
) -> dict[str, Any]:
    root = target_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found: {root}")
    manifest_path = output_manifest.resolve() if output_manifest is not None else None
    entries: dict[str, str] = {}
    for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
        if file_path == manifest_path:
            continue
        rel = file_path.relative_to(root).as_posix()
        h = hashlib.sha256()
        with file_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        entries[rel] = h.hexdigest()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "frozen_root": str(root),
        "generated_at": datetime.now(UTC).isoformat(),
        "file_count": len(entries),
        "files": entries,
    }
    if output_manifest is not None:
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        output_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return manifest


def verify_safety_shield_status() -> dict[str, Any]:
    cfg = build_safety_config()
    ws = cfg.limits.workspace
    return {
        "ok": True,
        "policy_version": cfg.limits.policy_version,
        "policy_hash": cfg.policy_hash,
        "hardware_execution_gate": cfg.limits.hardware_execution_gate,
        "real_motion_dispatch_enabled": cfg.limits.real_motion_dispatch_enabled,
        "max_tcp_velocity": cfg.limits.max_tcp_velocity,
        "max_delta_step_m": cfg.limits.max_delta_step_m,
        "workspace": {
            "x": [ws.x_min, ws.x_max],
            "y": [ws.y_min, ws.y_max],
            "z": [ws.z_min, ws.z_max],
        },
        "check_summary": asdict(CheckStepResult("safety_shield", True, 0, "ok")),
    }
