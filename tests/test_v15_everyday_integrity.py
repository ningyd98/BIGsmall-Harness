import math

import numpy as np
import pytest

from bigsmall_harness.envs.generalized_mujoco.contact_motion import (
    axis_rotation,
    pose_about_spout,
    rotate_vector,
)


def test_pouring_pose_keeps_spout_fixed_in_three_dimensions() -> None:
    rim = (0.50, -0.07, 0.091)
    offset = (0.01, -0.033, 0.105)
    upright = axis_rotation((0.0, 0.0, 1.0), 0.73)
    for angle in np.linspace(0.0, math.pi / 2.0, 31):
        position, orientation = pose_about_spout(
            rim, offset, upright, (0.0, 1.0, 0.0), float(angle)
        )
        spout = np.asarray(position) + rotate_vector(offset, orientation)
        assert tuple(spout) == pytest.approx(rim, abs=1e-10)
    assert orientation != upright


def test_axis_rotation_uses_mujoco_scalar_first_quaternions() -> None:
    orientation = axis_rotation((0.0, -1.0, 0.0), math.pi / 2.0)
    assert rotate_vector((1.0, 0.0, 0.0), orientation) == pytest.approx((0.0, 0.0, 1.0))


def test_ft_ablation_changes_actual_physics_substeps() -> None:
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
    from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene

    outcomes = []
    for enabled in (True, False):
        runtime = SceneRuntime(build_scene("S-F3", 2026128840))
        try:
            runtime.contact_motion.enable_ft_shield = enabled
            hand = runtime.model.body("hand").id
            runtime.data.xfrc_applied[hand] = (0, 0, 65, 0, 0, 0)
            count, block = runtime.contact_motion.guarded_steps(12, 18.0, 3.5)
            stats = runtime.telemetry()
            assert stats["peak_wrist_force_n"] > 18.0
            outcomes.append((count, block, stats["ft_shield_blocks"]))
        finally:
            runtime.close()
    assert outcomes[0] == (1, "FORCE_LIMIT_EXCEEDED", 1)
    assert outcomes[1] == (12, None, 0)


def test_everyday_planner_and_executor_never_dispatch_on_method_labels() -> None:
    import ast
    import inspect

    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite
    from bigsmall_harness.runtime.generalized_planner import MethodScenePlanner

    for cls in (EverydayContactSuite, MethodScenePlanner):
        tree = ast.parse(inspect.getsource(cls))
        decisive = (
            node.test if isinstance(node, (ast.If, ast.IfExp)) else node.subject
            for node in ast.walk(tree)
            if isinstance(node, (ast.If, ast.IfExp, ast.Match))
        )
        for expression in decisive:
            assert not any(
                (isinstance(item, ast.Attribute) and item.attr in {"method", "agent_id"})
                or (isinstance(item, ast.Name) and item.id in {"method", "agent_id"})
                for item in ast.walk(expression)
            )
