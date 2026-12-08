#!/usr/bin/env python3
"""Isaac Sim cross-engine availability/alignment probe (headless, no paid calls)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from bigsmall_harness.envs.isaac_adapter import IsaacFrankaAdapter
from bigsmall_harness.schemas import ActionPayload


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "v14" / "isaac_alignment.json"
    isaac_python = root.parent / "BIGsmall" / "cache" / "isaac-sim-6.0" / "bin" / "python"
    availability: dict[str, object] = {
        "isaac_python": str(isaac_python),
        "isaac_python_exists": isaac_python.is_file(),
    }
    if not isaac_python.is_file():
        availability.update(status="BLOCKED_HOST_ENV", reason="isaac python missing")
    else:
        env = os.environ.copy()
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        env["ISAAC_SIM_HEADLESS"] = "1"
        probe = subprocess.run(
            [str(isaac_python), "-c", "import isaacsim; print('ISAACSIM_IMPORT_OK')"],
            cwd=str(root.parent / "BIGsmall"),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        availability.update(
            import_exit_code=probe.returncode,
            import_stdout=probe.stdout[-2000:],
            import_stderr=probe.stderr[-2000:],
        )
        if probe.returncode != 0:
            availability.update(status="BLOCKED_HOST_ENV", reason="isaacsim import failed")
        else:
            adapter = IsaacFrankaAdapter(bigsmall_root=str(root.parent / "BIGsmall"))
            observations = []
            for seed in (0, 1, 2):
                observation = adapter.start_episode(
                    task_id="isaac_franka_smoke", seed=seed, episode_id=f"v14-isaac-{seed}"
                )
                feedback = adapter.step(
                    ActionPayload(
                        action_id="isaac-smoke", kind="skill", skill_name="SCAN"
                    )
                )
                observations.append(
                    {
                        "seed": seed,
                        "accepted": feedback.accepted,
                        "error_code": feedback.error_code,
                        "status": observation.metadata.get("status"),
                    }
                )
            success = all(item["accepted"] for item in observations)
            availability.update(
                status="VALIDATED" if success else "PARTIAL",
                seeds=observations,
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(availability, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(availability, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
