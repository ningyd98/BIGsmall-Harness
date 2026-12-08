#!/usr/bin/env python3
"""最终验收：运行时、AST、单测、Node 构建、冻结仓库 SHA-256 与 Git 状态。"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def run(cmd: list[str], *, cwd: Path, timeout: float = 900.0) -> dict[str, object]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, "PYTHONPATH": "src", "MUJOCO_GL": "egl"},
        )
        return {
            "cmd": cmd,
            "exit_code": proc.returncode,
            "ok": proc.returncode == 0,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-2000:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"cmd": cmd, "exit_code": None, "ok": False, "error": str(exc)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    py = repo / ".venv/bin/python"
    node = Path("/usr/bin/node")
    npm = Path("/usr/bin/npm")
    frozen = Path("/home/ningyd/文档/ChatGPT/BIGsmall")
    report: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "repo": str(repo),
        "branch": run(["git", "branch", "--show-current"], cwd=repo, timeout=30),
        "git_log": run(["git", "log", "-n", "5", "--oneline"], cwd=repo, timeout=30),
        "git_status": run(["git", "status", "--short"], cwd=repo, timeout=30),
        "git_diff_stat": run(["git", "diff", "--stat"], cwd=repo, timeout=30),
        "remotes": run(["git", "remote", "-v"], cwd=repo, timeout=30),
        "doctor": run(
            [str(py), "-m", "bigsmall_harness", "env", "doctor", "--skip-probes"],
            cwd=repo,
        ),
        "safety": run([str(py), "-m", "bigsmall_harness", "safety", "verify-shield"], cwd=repo),
        "dev_check": run(
            [str(py), "-m", "bigsmall_harness", "dev", "check"], cwd=repo, timeout=600
        ),
        "pytest": run([str(py), "-m", "pytest", "-q"], cwd=repo, timeout=1800),
        "node_version": run([str(node), "--version"], cwd=repo, timeout=30),
        "node_build": run([str(npm), "run", "build"], cwd=repo / "studio-web", timeout=600),
        "frozen_repo_sha256": {
            str(path.relative_to(frozen)): sha256(path)
            for path in (
                frozen / "results/thesis_g1_g4_summary_20261205/summary.json",
                frozen / "results/thesis_g1_g4_summary_20261205/summary.md",
            )
        },
    }
    out = repo / "results/v13/final_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False)[:12000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
