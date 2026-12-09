#!/usr/bin/env python3
"""Run three real Isaac Sim 6.0 smoke processes and collect evidence."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    sibling = repo.parent / "BIGsmall"
    isaac_python = sibling / "cache" / "isaac-sim-6.0" / "bin" / "python"
    app = sibling / "scripts" / "phase9" / "isaac_standalone_app.py"
    out = repo / "results" / "v14" / "isaac_smoke"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["ISAAC_SIM_HEADLESS"] = "1"
    env["PYTHONPATH"] = str(sibling / "src")
    rows = []
    for seed in (0, 1, 2):
        run_dir = out / f"seed-{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                str(isaac_python),
                str(app),
                "--headless",
                "--smoke",
                "--physics-steps",
                "24",
                "--output",
                str(run_dir),
            ],
            cwd=str(sibling),
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        evidence_path = run_dir / "isaac_smoke_evidence.json"
        evidence = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
        rows.append(
            {
                "seed": seed,
                "exit_code": proc.returncode,
                "status": evidence.get("status"),
                "validation_claimed": evidence.get("validation_claimed", False),
                "physics_steps": evidence.get("physics_steps"),
                "simulation_time": evidence.get("simulation_time"),
                "robot_positions": evidence.get("robot_state", {}).get("positions"),
                "tcp_pose": evidence.get("tcp_pose"),
                "sensors": evidence.get("sensor_samples"),
            }
        )
    payload = {
        "engine": "isaac_sim_6.0",
        "runs": rows,
        "passed": sum(1 for row in rows if row["status"] == "ISAAC_SMOKE_VALIDATED"),
        "status": (
            "VALIDATED"
            if all(row["status"] == "ISAAC_SMOKE_VALIDATED" for row in rows)
            else "INCOMPLETE"
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
