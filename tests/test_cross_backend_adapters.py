from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bigsmall_harness.devtools import GpuSnapshot, load_runtimes_manifest
from bigsmall_harness.envs import (
    IsaacFrankaAdapter,
    LiberoBenchmarkAdapter,
    MoveItDryRunAdapter,
    list_benchmarks,
)
from bigsmall_harness.evaluation import load_eval_matrix
from bigsmall_harness.schemas import ActionPayload


def test_registry_exposes_all_m3_backends() -> None:
    names = {b.name for b in list_benchmarks()}
    assert {
        "fake_manipulation",
        "libero",
        "bigsmall_franka",
        "ros2_moveit_dry_run",
        "isaac_franka",
    } <= names


def test_exp6_matrix_config_loads_all_four_conditions() -> None:
    spec, presets = load_eval_matrix(Path("configs/matrices/exp6_libero_world_clock.yaml"))
    assert spec.benchmark == "libero"
    assert len(presets) == 4
    by_id = {p.agent_id: p for p in presets}
    assert by_id["exp6_pause_cloud_only"].pause_world_during_thinking is True
    assert by_id["exp6_world_clock_cloud_only"].pause_world_during_thinking is False
    assert by_id["exp6_bigsmall_lite"].compression_enabled is True
    assert by_id["exp6_bigsmall_full"].enable_recovery is True


def test_libero_adapter_manifest_schema_is_valid_even_without_libero_in_core_venv() -> None:
    adapter = LiberoBenchmarkAdapter(suite="libero_spatial", perturbation_mode="object_shift")
    manifest = adapter.manifest()
    assert manifest.benchmark == "libero"
    assert manifest.runtime_profile == "libero"
    assert manifest.clock_domain == "SIM_TIME_V1"
    assert manifest.capabilities.supports_non_pausing_hold is True
    info = adapter.query("suite_info")
    assert info["perturbation_mode"] == "object_shift"


def test_moveit_adapter_rejects_any_hardware_dispatch_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MoveItDryRunAdapter()
    adapter.start_episode(task_id="moveit_reachable_dry_run", seed=0, episode_id="ep-mv-1")

    def _unsafe_evidence() -> dict[str, Any]:
        return {
            "status": "MOVEIT_DRY_RUN_VALIDATED",
            "validation_claimed": True,
            "sent_to_hardware": True,
            "direct_moveit_execute_called": False,
            "hardware_motion_observed": False,
        }

    monkeypatch.setattr(adapter, "_run_moveit_plan_only", _unsafe_evidence)
    fb = adapter.step(ActionPayload(action_id="a1", kind="skill", skill_name="PLAN"))
    assert fb.accepted is False
    assert fb.safety_violation is True
    assert fb.error_code == "HARDWARE_SAFETY_INVARIANT_VIOLATED"


def test_isaac_adapter_blocks_when_vram_guard_detects_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = IsaacFrankaAdapter(vram_guard_mib=4000)
    adapter.start_episode(task_id="isaac_franka_smoke", seed=0, episode_id="ep-is-1")
    monkeypatch.setattr(
        "bigsmall_harness.envs.isaac_adapter.probe_gpu",
        lambda _root: GpuSnapshot(
            available=True,
            name="RTX 4070 Ti SUPER",
            memory_total_mib=16376,
            memory_used_mib=10200,
            memory_free_mib=6176,
        ),
    )
    fb = adapter.step(ActionPayload(action_id="a1", kind="skill", skill_name="SMOKE"))
    assert fb.accepted is False
    assert fb.error_code == "GPU_VRAM_CONFLICT"
    assert load_runtimes_manifest().gpu_policy.vram_guard_enabled is True
