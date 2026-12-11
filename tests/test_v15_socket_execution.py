"""Focused checks for camera-calibrated plug and slot evidence."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest

from bigsmall_harness.envs.generalized_mujoco.contact_motion import (
    axis_rotation,
    rotate_vector,
)
from bigsmall_harness.envs.generalized_mujoco.everyday_suite import EverydayContactSuite
from bigsmall_harness.perception.everyday_contact import EverydayPerception, SocketFeature


def test_grasp_transform_reprojects_pin_tip_when_tool_moves() -> None:
    frame = EverydayPerception(
        plug_center_m=(0.51, 0.11, 0.19),
        plug_top_normal=(0.0, 0.0, 1.0),
        plug_axis=(1.0, 0.0, 0.0),
    )
    tcp = (0.50, 0.12, 0.17)
    rotated = axis_rotation((0, 0, 1), math.pi / 2)

    observed = EverydayContactSuite._plug_pose_in_tool(frame, tcp, rotated)

    assert observed is not None
    tip_in_tool, _ = observed
    assert tip_in_tool == pytest.approx((-0.010, -0.010, -0.034))
    new_tcp = np.array([0.63, -0.04, 0.17])
    assert new_tcp + rotate_vector(tip_in_tool, (1.0, 0.0, 0.0, 0.0)) == pytest.approx(
        (0.62, -0.05, 0.136)
    )


def test_socket_matching_retains_confirmed_slot_through_occlusion() -> None:
    reference = (0.57, -0.08, 0.032)
    hidden = EverydayPerception()
    near = (0.572, -0.079, 0.032)
    partial = EverydayPerception(socket_slots=(SocketFeature(None, near, "free", 0.9),))

    assert EverydayContactSuite._socket_match(hidden, "slot_a", reference) == reference
    assert EverydayContactSuite._socket_match(partial, "slot_a", reference) == near


def test_visible_occupancy_conflict_invalidates_cached_slot() -> None:
    reference = (0.57, -0.08, 0.032)
    occupied = (0.572, -0.079, 0.032)
    conflict = EverydayPerception(
        free_socket_id="slot_b",
        socket_slots=(SocketFeature("slot_a", occupied, "occupied", 0.9),),
    )

    assert EverydayContactSuite._socket_match(conflict, "slot_a", reference) is None


def test_offcenter_collar_fragment_does_not_overrule_the_saved_slot() -> None:
    reference = (0.483, -0.044, 0.032)
    partial = EverydayPerception(
        socket_slots=(
            SocketFeature("slot_a", (0.489, -0.028, 0.032), "occupied", 1.0),
            SocketFeature("slot_b", (0.497, 0.028, 0.032), "unknown", 0.5),
        ),
    )

    assert EverydayContactSuite._socket_match(partial, "slot_a", reference) == reference


def test_fragmentary_wrist_fit_cannot_shift_the_saved_slot_anchor() -> None:
    reference = (0.57, -0.08, 0.032)
    fragment = (0.555, -0.080, 0.032)
    occluded = EverydayPerception(
        free_socket_id="slot_a",
        free_socket_m=fragment,
        socket_slots=(SocketFeature("slot_a", fragment, "free", 1.0),),
    )

    assert EverydayContactSuite._socket_match(occluded, "slot_a", reference) == reference


@pytest.mark.parametrize(
    "occupancy, height, seated",
    [("unknown", 0.036, True), ("free", 0.036, False), ("unknown", 0.054, False)],
)
def test_released_plug_tracks_nearby_collar_on_shifted_strip(
    occupancy: Literal["free", "unknown"], height: float, seated: bool
) -> None:
    reference = (0.464, 0.018, 0.032)
    observed = (0.455, 0.006, 0.032)
    frame = EverydayPerception(
        plug_center_m=(0.450, 0.014, 0.032 + height),
        plug_top_normal=(0.0, 0.0, 1.0),
        socket_slots=(
            SocketFeature("slot_a", (0.477, -0.055, 0.032), "occupied", 1.0),
            SocketFeature("slot_b", observed, occupancy, 0.5),
        ),
    )
    assert EverydayContactSuite._seated_plug_visible(frame, reference) is seated


def test_clear_flush_roof_can_verify_the_original_collar_with_partial_deck_pixels() -> None:
    reference = (0.478, -0.043, 0.032)
    frame = EverydayPerception(
        plug_center_m=(0.483, -0.043, 0.068),
        plug_top_normal=(0.0, 0.0, 1.0),
        socket_slots=(SocketFeature(None, (0.482, -0.061, 0.032), "unknown", 0.5),),
    )

    assert EverydayContactSuite._seated_plug_visible(frame, reference)


@pytest.mark.parametrize("seed, free", [(2026128903, "slot_b"), (2026128904, "slot_a")])
def test_native_socket_sign_survives_sparse_depth_and_adjacent_collars(
    seed: int, free: str
) -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    adapter = GeneralizedMujocoAdapter()
    try:
        observation = adapter.start_episode(task_id="S-F3b", seed=seed, episode_id="two-collars")
        result = perceive_everyday(observation, "S-F3b", instruction="Find the free socket.")
        assert result.free_socket_id == free
        assert {slot.socket_id: slot.occupancy for slot in result.socket_slots} == {
            "slot_a": "free" if free == "slot_a" else "occupied",
            "slot_b": "free" if free == "slot_b" else "occupied",
        }
    finally:
        adapter.close()
