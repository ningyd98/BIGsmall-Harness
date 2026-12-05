from __future__ import annotations

from pathlib import Path

import pytest

from bigsmall_harness.devtools import default_repo_root, resolve_worker_launch
from bigsmall_harness.evaluation import AgentPresetConfig, HarnessEvalRunner
from bigsmall_harness.protocols import SubprocessBenchmarkHost
from bigsmall_harness.schemas import ActionPayload

LIBERO_PY = default_repo_root() / ".envs" / "libero" / "bin" / "python"


@pytest.mark.libero
@pytest.mark.skipif(not LIBERO_PY.exists(), reason=".envs/libero not installed")
def test_libero_isolated_subprocess_world_clock_and_dual_track_actions(tmp_path: Path) -> None:
    py_exe, extra_env = resolve_worker_launch("libero")
    with SubprocessBenchmarkHost(
        "bigsmall_harness.envs.libero_adapter:LiberoBenchmarkAdapter",
        adapter_kwargs={
            "suite": "libero_spatial",
            "camera_size": 128,
            "control_freq": 20,
            "perturbation_mode": "object_shift",
            "max_tasks": 2,
        },
        python_executable=py_exe,
        extra_env=extra_env,
        startup_timeout_s=90.0,
    ) as client:
        manifest = client.manifest()
        assert manifest.benchmark == "libero"
        assert len(manifest.tasks) == 2

        obs0 = client.start_episode(task_id="libero_spatial:0", seed=0, episode_id="ep-libero-1")
        assert obs0.clock_domain == "SIM_TIME_V1"
        assert len(obs0.cameras) == 2
        assert {c.camera_id for c in obs0.cameras} == {"agentview_rgb", "eye_in_hand_rgb"}

        # Non-pausing world clock hold advances real LIBERO physics time
        # and preserves EGL rendering + context_hash stability across requests.
        fb_hold = client.hold("ep-libero-1", 0.5)
        assert fb_hold.accepted is True
        assert fb_hold.sim_time_s == pytest.approx(0.5, abs=0.06)
        assert fb_hold.observation is not None
        assert fb_hold.observation.context_hash == obs0.context_hash
        import base64
        import io

        import numpy as np
        from PIL import Image

        cam0 = fb_hold.observation.cameras[0]
        assert cam0.rgb_png_base64 is not None
        arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(cam0.rgb_png_base64))), dtype=float)
        assert float(arr.mean()) > 20.0

        # Dual-track directional delta & adaptive action chunk L=2
        fb_delta = client.step(
            "ep-libero-1",
            ActionPayload(
                action_id="a1",
                kind="directional_delta",
                delta_pose=(0.0, 0.0, 0.03),
                params={"repeats": 4},
            ),
        )
        assert fb_delta.accepted is True

        fb_chunk = client.step(
            "ep-libero-1",
            ActionPayload(
                action_id="a2",
                kind="action_chunk",
                chunk=(
                    {"delta_pose": [0.02, 0.0, 0.0], "gripper": -1.0, "repeats": 3},
                    {"delta_pose": [0.0, 0.02, 0.0], "gripper": -1.0, "repeats": 3},
                ),
            ),
        )
        assert fb_chunk.accepted is True
        ev = client.stop_episode("ep-libero-1")
        assert ev.safety_violation is False
        assert ev.native_metrics["suite"] == "libero_spatial"

    # Also verify end-to-end HarnessEvalRunner dry-run and live run
    runner = HarnessEvalRunner(
        results_root=tmp_path / "runs",
        transport="subprocess",
        adapter_kwargs={"suite": "libero_spatial", "camera_size": 128, "max_tasks": 1},
    )
    summary = runner.run(
        run_id="libero-smoke-1",
        benchmark="libero",
        presets=(AgentPresetConfig(agent_id="hold_v1", planner_kind="hold", max_turns=2),),
        task_filter={"libero_spatial:0"},
        seed_filter={0},
    )
    assert summary["total_cases"] == 1
    assert summary["safety_violations"] == 0
