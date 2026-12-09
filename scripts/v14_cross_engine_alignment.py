#!/usr/bin/env python3
"""Compare Isaac Sim and MuJoCo TCP positions from identical joint states."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    isaac_root = repo / "results" / "v14" / "isaac_smoke"
    scene = repo.parent / "BIGsmall" / "assets" / "robots" / "franka_panda" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    rows = []
    for seed in (0, 1, 2):
        evidence = json.loads(
            (isaac_root / f"seed-{seed}" / "isaac_smoke_evidence.json").read_text()
        )
        positions = evidence["robot_state"]["positions"]
        data = mujoco.MjData(model)
        for index, value in enumerate(positions, start=1):
            joint = model.joint(f"joint{index}")
            data.qpos[joint.qposadr[0]] = float(value)
        mujoco.mj_forward(model, data)
        tcp = np.asarray(data.site("tcp").xpos, dtype=float)
        isaac = np.array(
            [
                evidence["tcp_pose"]["x"],
                evidence["tcp_pose"]["y"],
                evidence["tcp_pose"]["z"],
            ],
            dtype=float,
        )
        delta = tcp - isaac
        rows.append(
            {
                "seed": seed,
                "mujoco_tcp_m": tcp.tolist(),
                "isaac_tcp_m": isaac.tolist(),
                "delta_m": delta.tolist(),
                "error_m": float(np.linalg.norm(delta)),
            }
        )
    rmse = math.sqrt(sum(row["error_m"] ** 2 for row in rows) / len(rows))
    payload = {
        "engine_a": "isaac_sim_6.0",
        "engine_b": "mujoco_3.3.7",
        "basis": "same_franka_joint_positions_static_tcp",
        "trajectory_rmse_claimed": False,
        "tcp_rmse_m": rmse,
        "max_error_m": max(row["error_m"] for row in rows),
        "runs": rows,
    }
    out = repo / "results" / "v14" / "isaac_mujoco_alignment.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
