from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import everyday_geometry


def test_pour_handle_capture_faces_support_torsional_contact() -> None:
    geometry = everyday_geometry("S-F2", 2026128822)
    world = ET.fromstring(f"<worldbody>{geometry.worldbody_xml}</worldbody>")
    for name in (
        "kettle_handle_geom",
        "kettle_handle_upper_ridge",
        "kettle_handle_lower_ridge",
    ):
        face = world.find(f"body[@name='kettle']/geom[@name='{name}']")
        assert face is not None
        assert face.get("condim") == "4"
        assert float(face.attrib["friction"].split()[1]) >= 0.015


@pytest.mark.parametrize("roof_visible", [True, False])
def test_high_return_levels_a_held_vessel_before_evaluating_release(roof_visible: bool) -> None:
    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite
    from bigsmall_harness.envs.generalized_mujoco.kinematics import MotionResult

    position = (0.52, 0.04, 0.18)
    orientation = (1.0, 0.0, 0.0, 0.0)
    leveling = []

    def move_line(_arm, target, _orientation, **_options):
        nonlocal position
        position = target
        return MotionResult(True)

    def move_pose(_arm, target, target_orientation, **_options):
        leveling.append((target, target_orientation))
        return MotionResult(False, "TEST_LIMIT")

    tool = SimpleNamespace(
        tcp_position=lambda: position,
        tcp_quat=lambda: orientation,
        gripper_width=lambda: 0.025,
    )
    suite = object.__new__(EverydayContactSuite)
    suite._arm = "single"
    suite._holding = True
    suite._tilt_axis = (0.0, 1.0, 0.0)
    suite._home_grasp = ((0.44, 0.18, 0.075), orientation)
    suite.runtime = SimpleNamespace(arms={"single": tool}, dual=False)
    suite.motion = SimpleNamespace(move_line=move_line, move_pose=move_pose)
    tilt = math.radians(80)
    suite._track_spout = lambda: (
        (0.51, 0.18, 0.20),
        (1.0, 0.0, 0.0),
        (0.0, -math.sin(tilt), math.cos(tilt)) if roof_visible else None,
    )

    result = suite._return_vessel()

    assert result.error_code == "TEST_LIMIT"
    (target, turned) = leveling[0]
    assert target[2] >= 0.25
    assert 0 < math.degrees(2 * math.acos(abs(turned[0]))) <= 28
    assert turned[1] < 0.0


def test_pour_stops_moving_when_the_grip_is_lost_during_dwell() -> None:
    from bigsmall_harness.envs.generalized_mujoco.contact_motion import ContactMotion
    from bigsmall_harness.envs.generalized_mujoco.kinematics import MotionResult

    width = 0.026
    motion_targets = []
    dwell_sizes = []

    def move_pose(_arm, target, _orientation, **_options):
        motion_targets.append(target)
        return MotionResult(True)

    def guarded_steps(count, _force, _torque):
        nonlocal width
        dwell_sizes.append(count)
        width = 0.004
        return count, None

    arm = SimpleNamespace(tcp_quat=lambda: (1.0, 0.0, 0.0, 0.0), gripper_width=lambda: width)
    motion = ContactMotion(SimpleNamespace(arms={"right": arm}, dual=False))
    motion.move_pose = move_pose
    motion.guarded_steps = guarded_steps

    result = motion.pour_around_spout("right", (0.1, 0.0, 0.0), (0.6, -0.05, 0.15), 0.15)

    assert result.error_code == "GRIP_LOST"
    assert len(motion_targets) == 3
    assert dwell_sizes == [15]


def test_upright_foot_location_uses_last_seen_stripe_when_occluded() -> None:
    import numpy as np

    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite

    suite = object.__new__(EverydayContactSuite)
    suite._arm = "single"
    suite._tilt_axis = (0.0, 1.0, 0.0)
    suite._spout_mark_local = (0.108, 0.0, 0.11425)
    tool = SimpleNamespace(tcp_position=lambda: (0.4, 0.15, 0.2), tcp_quat=lambda: (1, 0, 0, 0))
    suite.runtime = SimpleNamespace(arms={"single": tool})

    edge = suite._kettle_foot_edge(None, None, np.array([0.0, 0.0, 1.0]))

    assert edge == pytest.approx((0.354, 0.109, 0.2))


@pytest.mark.parametrize("braced", [True, False])
def test_pour_shift_confirmation_respects_physical_bracing(braced: bool) -> None:
    import numpy as np

    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite
    from bigsmall_harness.envs.generalized_mujoco.kinematics import MotionResult

    rim = (0.55, -0.06, 0.085)
    frames = iter([(0.53, -0.06, 0.085), (0.55, -0.085, 0.085), (0.55, -0.087, 0.085)])
    stops = []

    def refresh():
        return SimpleNamespace(
            beads=None, target_cup_mouth_m=next(frames), target_cup_normal=(0.0, 0.0, 1.0)
        )

    def pour_around_spout(*_args, stop_predicate, **_kwargs):
        stops.extend(stop_predicate() for _ in range(3))
        return MotionResult(True)

    suite = object.__new__(EverydayContactSuite)
    suite._arm = "right"
    suite._holding = True
    suite._spout_offset = (0.12, 0.0, 0.0)
    suite._stabilizer_contact = braced
    suite._cup_target = rim
    suite._tilt_axis = (0.0, 1.0, 0.0)
    suite.runtime = SimpleNamespace(dual=True)
    suite.motion = SimpleNamespace(pour_around_spout=pour_around_spout)
    suite._pour_standoff = lambda: np.zeros(3)
    suite._refresh = refresh

    assert suite._pour().success
    assert stops == ([False, False, True] if braced else [True, True, True])


def test_pour_alignment_uses_visible_roof_when_spout_stripe_is_occluded() -> None:
    from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite

    angle = math.radians(30)
    suite = object.__new__(EverydayContactSuite)
    suite._arm = "right"
    suite._tilt_axis = (0.0, 1.0, 0.0)
    suite._spout_mouth_in_vessel = (0.125, -0.065, 0.024)
    suite._track_spout = lambda: (None, None, (0.0, -math.sin(angle), math.cos(angle)))
    tool = SimpleNamespace(tcp_quat=lambda: (1.0, 0.0, 0.0, 0.0))
    suite.runtime = SimpleNamespace(arms={"right": tool})

    suite._track_alignment_spout()

    expected_height = -0.065 * math.sin(angle) + 0.024 * math.cos(angle)
    assert suite._spout_offset[2] == pytest.approx(expected_height)
