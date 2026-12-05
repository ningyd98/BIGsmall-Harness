from __future__ import annotations

import pytest

from bigsmall_harness.devtools import (
    EnvDoctor,
    GpuSnapshot,
    format_shell_exports,
    load_runtimes_manifest,
    render_profile_exports,
    resolve_worker_launch,
)


def test_load_runtimes_manifest_has_all_m3_profiles_and_locked_safety() -> None:
    manifest = load_runtimes_manifest()
    assert manifest.schema_version == 1
    assert {"core_harness", "libero", "bigsmall_mujoco", "ros2_moveit", "isaac_sim"} <= set(
        manifest.runtimes
    )
    assert manifest.safety_boundary.hardware_execution_gate == "LOCKED"
    assert manifest.safety_boundary.real_motion_dispatch_enabled is False


def test_render_profile_exports_warns_on_isaac_vram_conflict() -> None:
    busy_gpu = GpuSnapshot(
        available=True,
        name="RTX 4070 Ti SUPER",
        memory_total_mib=16376,
        memory_used_mib=9800,
        memory_free_mib=6576,
    )
    exports, warnings = render_profile_exports("isaac_sim", gpu_override=busy_gpu)
    assert exports["SIM_BACKEND"] == "isaac"
    assert exports["REAL_MOTION_DISPATCH_ENABLED"] == "false"
    assert len(warnings) == 1
    assert "ollama_local" in warnings[0]
    assert "export SIM_BACKEND=isaac" in format_shell_exports(exports)


def test_resolve_worker_launch_points_to_profile_python() -> None:
    py_exe, env_map = resolve_worker_launch("libero")
    assert py_exe.endswith(".envs/libero/bin/python")
    assert "src" in env_map["PYTHONPATH"]
    with pytest.raises(KeyError, match="unknown runtime profile"):
        render_profile_exports("nonexistent_profile")


def test_env_doctor_offline_skip_probes_passes() -> None:
    report = EnvDoctor().run(skip_subprocess_probes=True)
    assert report.safety_boundary_ok is True
    assert report.ok is True


def test_resolve_worker_launch_preserves_venv_symlink() -> None:
    py_exe, _ = resolve_worker_launch("core_harness")
    assert py_exe.endswith("/.venv/bin/python")
