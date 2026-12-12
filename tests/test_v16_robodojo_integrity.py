"""Offline ablation and zero-privileged-input tests at the RoboDojo bridge boundary."""

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

from bigsmall_harness.devtools.leak_audit import DEFAULT_ONLINE_SCAN_PATHS, run_leak_audit
from bigsmall_harness.integrations.robodojo.middleware_bridge import MiddlewareBridge

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ("src/bigsmall_harness/integrations/robodojo", "integrations/robodojo/xpolicy")
FLAGS = ("enable_gate", "enable_recovery", "enable_safety_shield", "enable_context_compression")


def bridge(*enabled: str) -> MiddlewareBridge:
    return MiddlewareBridge(**{flag: flag in enabled for flag in FLAGS})


def observation() -> tuple[np.ndarray, np.ndarray]:
    state = np.array([-0.2, 0, 0.76, 1, 0, 0, 0, 1, 0.2, 0, 0.76, 1, 0, 0, 0, 1])
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    return state, image


def test_configs_select_only_real_ablation_flags() -> None:
    path = ROOT / "configs/agents"
    full = yaml.safe_load((path / "v16_robodojo_bigsmall_full.yaml").read_text())
    raw = yaml.safe_load((path / "v16_robodojo_raw_vlm.yaml").read_text())
    for flag in FLAGS:
        assert full.pop(flag) is True
        assert raw.pop(flag) is False
    assert raw == full
    assert full["model"] == "Qwen3.5-9B-MLX-4bit"


def test_shield_clips_normalizes_and_holds_invalid_at_frame_granularity() -> None:
    state, _ = observation()
    actions = np.tile(state, (40, 1))
    actions[:, :3] = [-1.0, 0.9, -0.3]
    actions[:, 3:7] = [3, 0, 0, 0]
    actions[:, 7] = 2
    actions[6, 8] = np.nan
    actions[9, 11:15] = 0
    shield = bridge("enable_safety_shield")
    safe = shield.condition_chunk(state, actions)
    assert np.isfinite(safe).all()
    assert np.allclose(safe[-1, :3], [-0.55, 0.45, 0.745])
    assert np.allclose(np.linalg.norm(safe[:, 3:7], axis=1), 1.0)
    assert np.all(safe[:, 7] == 1)
    assert (
        np.linalg.norm(np.diff(np.vstack([state, safe])[:, :3], axis=0), axis=1).max() <= 0.02500001
    )
    np.testing.assert_equal(safe[5], safe[6])
    np.testing.assert_equal(safe[8], safe[9])
    np.testing.assert_equal(bridge().condition_chunk(state, actions), actions)
    assert shield.metrics["safety_blocks"] == 2
    assert shield.metrics["safety_clips"] > 0


def test_swept_capsules_block_convergence() -> None:
    state, _ = observation()
    actions = np.tile(state, (25, 1))
    actions[:, [0, 8]] = 0
    shield = bridge("enable_safety_shield")
    safe = shield.condition_chunk(state, actions)
    assert np.all(safe[:, 8] - safe[:, 0] >= 0.05)
    assert shield.metrics["safety_blocks"] > 0
    assert np.all(bridge().condition_chunk(state, actions)[:, [0, 8]] == 0)


def test_blocked_convergence_projects_millimetre_overshoot_before_holding() -> None:
    state, _ = observation()
    state[[0, 8, 2, 10]] = [-0.04, 0.04, 0.742, 0.745]
    state[[3, 11, 7, 15]] = [2, 3, -0.2, 1.2]
    actions = state[None, :].copy()
    actions[0, [0, 8, 2, 7, 15]] = [-0.02, 0.02, 0.745, 1, 0]
    shield = bridge("enable_safety_shield")
    hold = shield.condition_chunk(state, actions)[0]
    np.testing.assert_allclose(
        hold, [-0.04, 0, 0.745, 1, 0, 0, 0, 0, 0.04, 0, 0.745, 1, 0, 0, 0, 1]
    )
    assert shield.metrics["safety_blocks"] == shield.metrics["safety_clips"] == 1
    np.testing.assert_equal(bridge().condition_chunk(state, actions), actions)


@pytest.mark.parametrize("split", [False, True])
def test_deep_overshoot_returns_monotonically_then_resumes_shielded_motion(split: bool) -> None:
    state, _ = observation()
    state[2] = 0.68
    actions = np.tile(state, (4, 1))
    actions[:, [0, 2, 7]] = [-0.19, 0.76, 0]
    shield = bridge("enable_safety_shield")
    if split:
        first = shield.condition_chunk(state, actions[:2])
        safe = np.vstack([first, shield.condition_chunk(first[-1], actions[2:])])
    else:
        safe = shield.condition_chunk(state, actions)
    # Even a reachable request on the last recovery step must wait until re-entry.
    np.testing.assert_allclose(safe[:, 2], [0.705, 0.73, 0.745, 0.76])
    np.testing.assert_allclose(safe[:3, 0], -0.2)
    np.testing.assert_equal(safe[:3, 7], 1)
    np.testing.assert_equal(safe[3], actions[3])
    steps = np.diff(np.vstack([state, safe])[:, :3], axis=0)
    assert np.all(np.linalg.norm(steps, axis=1) <= 0.025)
    assert np.all(steps[:, 2] > 0)
    assert shield.metrics["safety_blocks"] == shield.metrics["safety_clips"] == 3


@pytest.mark.parametrize("xs", [(-0.02, 0.02), (0.54, 0.55), (0.55, 0.55)])
def test_close_projected_tips_separate_inside_box_without_crossing(xs: tuple[float, float]) -> None:
    state, _ = observation()
    state[[0, 8]] = xs
    state[[2, 10]] = 0.742
    shield = bridge("enable_safety_shield")
    safe = shield.condition_chunk(state, np.tile(state, (4, 1)))
    distance = safe[:, 8] - safe[:, 0]
    assert np.all(np.diff(np.r_[xs[1] - xs[0], distance]) >= 0)
    # Two 5 mm tip radii plus the original 50 mm surface clearance.
    assert distance[-1] >= 0.06
    for offset in (0, 8):
        xyz = slice(offset, offset + 3)
        steps = np.diff(np.vstack([state, safe])[:, xyz], axis=0)
        assert np.all(np.linalg.norm(steps, axis=1) <= 0.025)
        assert np.all(np.abs(safe[:, offset]) <= 0.55)
        assert np.all(np.diff(safe[:, offset + 2]) >= 0)
        assert safe[-1, offset + 2] >= 0.745
    if xs[0] < 0:
        np.testing.assert_allclose(safe[0, [0, 8]], [-0.03, 0.03])


def test_reentry_preserves_clearance_along_sweep_when_projection_loses_height() -> None:
    state, _ = observation()
    state[[0, 8, 2, 10]] = [-0.025, 0.025, 0.705, 0.745]
    actions = np.tile(state, (5, 1))
    actions[:, [0, 8]] = 0
    safe = bridge("enable_safety_shield").condition_chunk(state, actions)
    stream = np.vstack([state, safe])
    relative = stream[:, 8:11] - stream[:, :3]
    swept = np.linspace(relative[:-1], relative[1:], 101)
    assert np.all(np.linalg.norm(swept, axis=-1) >= 0.06)
    assert np.all(safe[-1, [2, 10]] >= 0.745)
    assert np.all(np.diff(stream[:, 2]) >= 0)


@pytest.mark.parametrize("unchanged_rgb", [False, True])
def test_two_consecutive_ik_or_image_stalls_request_lift_and_replan(unchanged_rgb: bool) -> None:
    state, black = observation()
    cmd = state.copy()
    cmd[2] += 0.010 if unchanged_rgb else 0.045
    # Isolate each failure: a tracked move with frozen camera, or a stuck arm with changed RGB.
    measured, new_image = (cmd, black) if unchanged_rgb else (state, 255 - black)
    for enabled in (False, True):
        mw = bridge("enable_gate") if enabled else bridge()
        assert not mw.observe_block(state, cmd, measured, black, new_image, num_steps=10)
        assert mw.observe_block(state, cmd, measured, black, new_image, num_steps=10) is enabled
        assert mw.metrics["ik_stall_blocks"] == (0 if unchanged_rgb else 2)
        assert mw.metrics["visual_stall_blocks"] == (2 if unchanged_rgb else 0)
        assert mw.metrics["stagnant_steps"] == 20
        assert mw.metrics["g3_interventions"] == int(enabled)
        if enabled:
            lift = mw.retreat(measured)
            assert 0 < lift[-1, 2] - measured[2] <= 0.04
            assert np.all(lift[:, 8:] == measured[8:])
            assert "Re-localize" in mw.context()[0]


def test_gate_streak_resets_after_an_intentional_hold() -> None:
    state, black = observation()
    cmd = state.copy()
    cmd[0] += 0.05
    mw = bridge("enable_gate")
    for frame in (cmd, state, cmd):
        assert not mw.observe_block(state, frame, state, black, black)


def test_g4_requires_observed_change_and_success_then_preserves_previous_subgoal() -> None:
    state, image = observation()
    first, second = (0.10, 0.05), (-0.2, 0.1)
    kind = "MOVE_AND_PLACE"
    for enabled in (False, True):
        mw = bridge("enable_recovery") if enabled else bridge()
        mw.observe_block(state, state, state, image, 255 - image)
        mw.finish_primitive(kind, "left", first, visual_change=False, success=True)
        assert mw.allow_primitive(kind, "left", first)
        mw.finish_primitive(kind, "left", first, visual_change=True, success=True)
        mw.finish_primitive(kind, "left", second, visual_change=True, success=False)
        assert mw.allow_primitive(kind, "right", (0.11, 0.05)) is (not enabled)
        assert mw.allow_primitive(kind, "left", second)
        text, _ = mw.context()
        assert ("Repair only" in text) is enabled
        assert ("0.100,0.050" in text) is enabled
        assert mw.metrics["verified_subgoals"] == int(enabled)
        assert mw.metrics["completed_resubmissions"] == 1
        assert mw.metrics["g4_duplicate_blocks"] == int(enabled)
        assert mw.metrics["duplicate_dispatches"] == int(not enabled)
        assert mw.allow_primitive("APPROACH_AND_GRASP", "left", (-0.3, 0.2))
        assert ("Repair only the failed step" in text) is enabled
        assert mw.metrics["g4_recoveries"] == 2 * int(enabled)


def test_verified_distinct_grasps_can_share_one_destination() -> None:
    mw = bridge("enable_recovery")
    state, image = observation()
    mw.observe_block(state, state, state, image, 255 - image)
    for pickup in ((-0.15, 0.10), (0.12, 0.10)):
        assert mw.allow_primitive("APPROACH_AND_GRASP", "left", pickup)
        mw.finish_primitive("APPROACH_AND_GRASP", "left", pickup, visual_change=True, success=True)
        assert mw.allow_primitive("MOVE_AND_PLACE", "left", (0.01, 0.2))
        mw.finish_primitive("MOVE_AND_PLACE", "left", (0.01, 0.2), visual_change=True, success=True)
        assert not mw.allow_primitive("MOVE_AND_PLACE", "left", (0.01, 0.2))


def test_retries_are_bounded_per_failed_region() -> None:
    mw = bridge("enable_recovery")
    for _ in range(3):
        mw.finish_primitive(
            "APPROACH_AND_GRASP", "left", (0.1, 0.1), visual_change=False, success=False
        )
    assert mw.metrics["g4_recoveries"] == 2
    assert not mw.allow_primitive("APPROACH_AND_GRASP", "left", (0.1, 0.11))
    assert mw.allow_primitive("APPROACH_AND_GRASP", "left", (0.2, 0.11))


def test_history_compression_and_window_keep_actual_images() -> None:
    compact, raw = bridge("enable_context_compression"), bridge()
    for i in range(6):
        for mw in (compact, raw):
            mw.remember(
                f"step {i}: " + "scene evidence " * 30, [f"head-{i}", f"left-{i}", f"right-{i}"]
            )
    brief, keyframes = compact.context()
    long, frames = raw.context()
    assert len(brief) < len(long) / 2
    assert keyframes == ["head-4", "head-5"]
    assert len(frames) == 18 and frames[0] == "head-0" and frames[-1] == "right-5"
    assert compact.metrics["context_compressions"] == 4
    assert raw.metrics["context_compressions"] == 0
    for i in range(12):
        raw.remember(f"later-{i}", [f"image-{i}-{j}" for j in range(3)])
    truncated, frames = raw.context()
    assert "step 0" not in truncated and frames[0] != "head-0"
    assert "later-11" in truncated and frames[-1] == "image-11-2"


def test_all_online_adapters_are_registered_and_avoid_task_specific_dispatch() -> None:
    task_names = {
        "insert_tubes",
        "stack_bowls",
        "pack_objects_into_box",
        "cover_blocks",
        "align_blocks",
        "organize_table",
        "classify_objects_by_language",
        "M_raw_vlm_agent",
        "M_bigsmall_harness_full",
    }
    protected = {
        "task_name",
        "method",
        "actor_root_state_w",
        "contact_forces",
        "Eval_Layout",
        "root_physx_view",
        "reward_manager",
        "object_pose",
        "root_state_w",
    }
    for relative in ADAPTERS:
        assert relative in DEFAULT_ONLINE_SCAN_PATHS
        files = sorted((ROOT / relative).rglob("*.py"))
        assert files
        for path in files:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert not any(name in node.value for name in task_names), path
                    assert node.value not in protected, path
                if isinstance(node, ast.Name):
                    assert node.id not in protected, path
                if isinstance(node, ast.Attribute):
                    assert node.attr not in protected, path
    audit = run_leak_audit(ROOT)
    assert audit.ok, audit.findings


def test_audit_checks_new_online_python_shell_and_yaml(tmp_path: Path) -> None:
    root = tmp_path / ADAPTERS[1]
    root.mkdir(parents=True)
    (root / "model.py").write_text('position = obs["root_state_w"]\npath = "Assets/Eval_Layout/0"')
    (root / "setup.sh").write_text("cat Assets/Eval_Layout/layout.json")
    (root / "deploy.yml").write_text("input: contact_forces")
    audit = run_leak_audit(tmp_path)
    assert audit.files_scanned == 3
    assert len(audit.findings) == 4
    assert {f.symbol for f in audit.findings} == {"root_state_w", "Eval_Layout", "contact_forces"}
