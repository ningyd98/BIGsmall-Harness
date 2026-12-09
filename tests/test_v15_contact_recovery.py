import numpy as np
import pytest

from bigsmall_harness.envs.generalized_mujoco.contact_motion import ContactMotion
from bigsmall_harness.envs.generalized_mujoco.kinematics import MotionResult


def test_stabilizer_reacts_to_live_wrist_load(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from bigsmall_harness.envs.generalized_mujoco.kinematics import DOWNWARD_QUAT

    surface = (0.4, -0.18, 0.03)
    position = np.array(surface)
    force = 0.0
    goal_heights: list[float] = []

    def solve(target: tuple[float, float, float], *_: object, **__: object) -> np.ndarray:
        goal_heights.append(target[2])
        return np.full(7, target[2])

    left = SimpleNamespace(
        q=np.zeros(7),
        actuator_ids=np.arange(7),
        tcp_position=lambda: tuple(position),
        tcp_quat=lambda: DOWNWARD_QUAT,
        solve_ik=solve,
    )
    runtime = SimpleNamespace(
        arms={"left": left},
        data=SimpleNamespace(ctrl=np.zeros(7)),
        mj_step_count=0,
        wrist_norms=lambda _arm: (force, 0.0),
        wrist_wrench=lambda _arm: (0.0, 0.0, force, 0.0, 0.0, 0.0),
    )
    runtime.set_support_step_hook = lambda hook: setattr(runtime, "support", hook)
    motion = ContactMotion(runtime)  # type: ignore[arg-type]
    descent: list[float] = []

    def move(
        _arm: str, target: tuple[float, float, float], *_: object, **__: object
    ) -> MotionResult:
        nonlocal force
        descent.append(target[2])
        position[:] = target
        if target[2] < surface[2] + 0.001:
            force = 4.1
        return MotionResult(True)

    monkeypatch.setattr(motion, "move_pose", move)
    monkeypatch.setattr(motion, "force_world", lambda _arm: np.array([0.0, 0.0, force]))
    acquired = motion.stabilize_surface("left", surface)
    assert acquired.success
    near_surface = [height for height in descent[:-1] if height <= surface[2] + 0.020001]
    assert near_surface[-1] <= surface[2] + 0.001
    assert np.all(-np.diff(near_surface) <= 0.0004 + 1e-10)
    assert descent[-1] > descent[-2]

    runtime.mj_step_count += 12
    force = 11.0
    runtime.support()
    assert goal_heights[-1] == pytest.approx(descent[-1] + 0.0005)

    runtime.mj_step_count += 12
    force = 1.5
    runtime.support()
    assert goal_heights[-1] == pytest.approx(descent[-1] + 0.00025)

    motion.end_support()
    assert runtime.support is None


def test_capsule_clearance_matches_individual_segment_calculation() -> None:
    from bigsmall_harness.envs.generalized_mujoco.runtime import (
        _minimum_capsule_clearance_m,
        segment_segment_distance,
    )

    rng = np.random.default_rng(41)
    for _ in range(30):
        p, q, r, t = rng.uniform(-1, 1, (4, 8, 3))
        q[0] = p[0]
        t[1] = r[1]
        q[2] = p[2] + t[2] - r[2]
        first = tuple((a, b, 0.020) for a, b in zip(p, q, strict=True))
        second = tuple((a, b, 0.017) for a, b in zip(r, t, strict=True))
        expected = min(
            segment_segment_distance(a, b, c, d) - a_radius - c_radius
            for a, b, a_radius in first
            for c, d, c_radius in second
        )
        assert _minimum_capsule_clearance_m(first, second) == pytest.approx(expected, abs=1e-11)
