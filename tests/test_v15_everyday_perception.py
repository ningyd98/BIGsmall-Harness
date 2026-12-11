"""Calibrated RGB-D contracts for the everyday scene detector."""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import pytest
from PIL import Image

from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload

_WIDTH, _HEIGHT = 320, 240
_FOCAL = 370.0
_HEIGHT_M = 0.8
_ORANGE = (232, 105, 26)
_CYAN = (22, 185, 196)
_GREEN = (20, 200, 74)
_RED = (225, 28, 24)
_HINGE_BLUE = (28, 61, 223)
_BEAD_BLUE = (30, 140, 242)
_AMBER = (239, 124, 26)
_YELLOW = (248, 233, 17)
_PURPLE = (215, 22, 210)


class _TopView:
    def __init__(self, camera_id: str = "overhead_rgbd", x: float = 0.50, y: float = 0.0) -> None:
        self.rgb = np.full((_HEIGHT, _WIDTH, 3), 110, np.uint8)
        self.depth = np.full((_HEIGHT, _WIDTH), _HEIGHT_M, np.float32)
        self.camera_id = camera_id
        self.origin = np.array([x, y, _HEIGHT_M])
        rows, cols = np.indices(self.depth.shape)
        self.ray = np.stack(
            ((cols - _WIDTH / 2) / _FOCAL, (_HEIGHT / 2 - rows) / _FOCAL, -np.ones_like(rows)),
            axis=-1,
        )

    def _expose(
        self, distance: np.ndarray | float, mask: np.ndarray, color: tuple[int, int, int]
    ) -> None:
        is_visible = mask & (distance < self.depth)
        self.rgb[is_visible] = color
        self.depth[is_visible] = np.broadcast_to(distance, self.depth.shape)[is_visible]

    def ellipse(
        self,
        center: tuple[float, float, float],
        radii: tuple[float, float],
        color: tuple[int, int, int],
        *,
        yaw: float = 0.0,
        inner_fraction: float = 0.0,
    ) -> None:
        distance = _HEIGHT_M - center[2]
        delta = (self.origin + self.ray * distance)[..., :2] - center[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        local = delta @ np.array([[c, -s], [s, c]])
        radial = np.sum((local / radii) ** 2, axis=-1)
        self._expose(distance, (radial <= 1) & (radial >= inner_fraction**2), color)

    def panel(
        self,
        center: np.ndarray,
        first: np.ndarray,
        second: np.ndarray,
        half_size: tuple[float, float],
        color: tuple[int, int, int],
    ) -> None:
        normal = np.cross(first, second)
        distance = ((center - self.origin) @ normal) / (self.ray @ normal)
        delta = self.origin + distance[..., None] * self.ray - center
        inside = (np.abs(delta @ first) <= half_size[0]) & (np.abs(delta @ second) <= half_size[1])
        self._expose(distance, inside & (distance > 0), color)

    def lid(self, hinge: tuple[float, float, float], angle_deg: float) -> None:
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        span = np.array([c, 0, s])
        normal = np.array([-s, 0, c])
        distance = ((np.asarray(hinge) - self.origin) @ normal) / (self.ray @ normal)
        delta = self.origin + distance[..., None] * self.ray - hinge
        extension = delta @ span
        width = np.abs(delta[..., 1]) < 0.064
        self._expose(distance, width & (extension > 0) & (extension < 0.146), _ORANGE)
        self._expose(distance, width & (extension >= 0.146) & (extension <= 0.158), _CYAN)

    def payload(self) -> CameraFramePayload:
        png = io.BytesIO()
        Image.fromarray(self.rgb).save(png, format="PNG")
        transform = np.diag([1.0, -1.0, -1.0, 1.0])
        transform[:3, 3] = self.origin
        return CameraFramePayload(
            camera_id=self.camera_id,
            width=_WIDTH,
            height=_HEIGHT,
            rgb_png_base64=base64.b64encode(png.getvalue()).decode("ascii"),
            depth_float32_base64=base64.b64encode(self.depth.tobytes()).decode("ascii"),
            intrinsics=(_FOCAL, _FOCAL, _WIDTH / 2, _HEIGHT / 2),
            camera_to_world=tuple(float(value) for value in transform.flat),
        )


def _observation(*cameras: CameraFramePayload) -> ObservationPayload:
    return ObservationPayload(
        observation_id="everyday-fixture",
        episode_id="everyday-fixture",
        step_index=0,
        sim_time_s=0.0,
        wall_time_s=0.0,
        context_hash="rgbd-only",
        cameras=cameras,
        metadata={
            "online_target_center_m": [8, 8, 8],
            "moka_markers": {"1": {"position_m": [7, 7, 7]}},
            "lid_angle_deg": 37,
            "free_slot": "slot_a",
        },
    )


@pytest.mark.parametrize("angle_deg", [5.0, 105.0])
def test_laptop_fits_directed_lid_plane(angle_deg: float) -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    hinge = (0.445, 0.015, 0.021)
    views = [_TopView(), _TopView("right_wrist_rgb", x=0.60, y=-0.08)]
    for view in views:
        view.lid(hinge, angle_deg)
        view.ellipse((0.445, -0.061, 0.021), (0.008, 0.008), _HINGE_BLUE)
        view.ellipse((0.445, 0.091, 0.021), (0.008, 0.008), _HINGE_BLUE)
        view.ellipse((0.608, -0.035, 0.023), (0.012, 0.010), _RED)

    estimate = perceive_everyday(
        _observation(*(view.payload() for view in views)), "S-F1b", instruction="Open the lid."
    )

    assert estimate.lid_angle_deg == pytest.approx(angle_deg, abs=1.5)
    assert estimate.lid_hinge_m == pytest.approx(hinge, abs=0.004)
    assert estimate.lid_hinge_axis == pytest.approx((0.0, -1.0, 0.0), abs=0.03)
    assert estimate.lid_lip_m == pytest.approx(
        (
            hinge[0] + 0.152 * math.cos(math.radians(angle_deg)),
            hinge[1],
            hinge[2] + 0.152 * math.sin(math.radians(angle_deg)),
        ),
        abs=0.004,
    )
    assert estimate.stabilize_m == pytest.approx((0.608, -0.035, 0.023), abs=0.004)
    assert set(estimate.camera_ids) == {"overhead_rgbd", "right_wrist_rgb"}


def test_laptop_recovers_angle_from_markers_when_lid_face_is_edge_on() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    angle = 89.0
    view = _TopView()
    view.lid((0.445, 0.015, 0.021), angle)
    view.rgb[np.all(view.rgb == _ORANGE, axis=-1)] = (80, 80, 80)
    view.ellipse((0.445, -0.061, 0.021), (0.008, 0.008), _HINGE_BLUE)
    view.ellipse((0.445, 0.091, 0.021), (0.008, 0.008), _HINGE_BLUE)
    view.ellipse((0.608, -0.035, 0.023), (0.012, 0.010), _RED)

    estimate = perceive_everyday(_observation(view.payload()), "S-F1", instruction="Open the lid.")

    assert estimate.lid_angle_deg == pytest.approx(angle, abs=1.5)


def test_laptop_tracks_lid_plane_with_occluded_lip_and_hinge_marks() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    hinge = (0.445, 0.015, 0.021)
    views = [_TopView(), _TopView("right_wrist_rgb", x=0.60, y=-0.08)]
    for view in views:
        view.lid(hinge, 111.0)
        view.rgb[np.all(view.rgb == _CYAN, axis=-1)] = (80, 80, 80)

    estimate = perceive_everyday(
        _observation(*(view.payload() for view in views)),
        "S-F1b",
        instruction="Open the lid.",
        hinge_reference=(hinge, (0.0, -1.0, 0.0)),
    )
    assert estimate.lid_lip_m is None
    assert estimate.lid_hinge_m is None
    assert estimate.lid_angle_deg == pytest.approx(111.0, abs=1.5)


def test_pour_uses_highest_visible_rim_instead_of_colored_cup_floor() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    view.ellipse((0.56, -0.07, 0.005), (0.041, 0.041), _CYAN)
    view.ellipse((0.56, -0.07, 0.085), (0.043, 0.043), (85, 134, 141), inner_fraction=0.90)
    view.ellipse((0.56, 0.07, 0.005), (0.041, 0.041), _ORANGE)
    view.ellipse((0.56, 0.07, 0.085), (0.043, 0.043), (143, 111, 73), inner_fraction=0.90)
    view.ellipse((0.56, -0.12, 0.006), (0.013, 0.005), _RED)
    view.ellipse((0.56, 0.02, 0.006), (0.013, 0.005), _RED)
    estimate = perceive_everyday(
        _observation(view.payload()),
        "S-F2b",
        instruction="左臂扶稳青色杯，右臂将蓝色液珠倒入青色杯。",
    )

    assert estimate.target_cup_mouth_m == pytest.approx((0.56, -0.07, 0.085), abs=0.004)
    assert estimate.stabilize_m == pytest.approx((0.56, -0.12, 0.006), abs=0.004)


@pytest.mark.parametrize("shift_m", [0.0, 0.025])
def test_pour_uses_instruction_target_and_separates_visible_beads(shift_m: float) -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    target = (0.61 + shift_m, 0.075, 0.085)
    other = (0.61, -0.075, 0.085)
    view.ellipse(target, (0.044, 0.044), _ORANGE, inner_fraction=0.84)
    view.ellipse(other, (0.044, 0.044), _CYAN, inner_fraction=0.84)
    view.ellipse((0.365, -0.041, 0.065), (0.013, 0.015), _GREEN)
    view.ellipse((0.436, 0.015, 0.090), (0.022, 0.005), _YELLOW)
    view.ellipse((target[0], target[1], 0.016), (0.006, 0.006), _BEAD_BLUE)
    view.ellipse((0.53, -0.13, 0.011), (0.006, 0.006), _BEAD_BLUE)

    estimate = perceive_everyday(
        _observation(view.payload()), "S-F2b", instruction="Pour into the orange cup, avoid cyan."
    )
    assert estimate.target_cup_color == "orange"
    assert estimate.target_cup_mouth_m == pytest.approx(target, abs=0.004)
    assert estimate.target_cup_radius_m == pytest.approx(0.038, abs=0.005)
    assert estimate.kettle_handle_m == pytest.approx((0.365, -0.041, 0.065), abs=0.004)
    assert estimate.kettle_spout_m == pytest.approx((0.455, 0.015, 0.090), abs=0.006)
    assert estimate.kettle_spout_direction == pytest.approx((1.0, 0.0, 0.0), abs=0.05)
    assert estimate.stabilize_m is not None
    assert estimate.stabilize_m[1] < target[1] - 0.02
    assert estimate.beads is not None
    assert estimate.beads.target_mouth_blue_fraction is not None
    assert estimate.beads.target_mouth_blue_fraction > 0.01
    assert estimate.beads.table_spill_blue_fraction is not None
    assert estimate.beads.table_spill_blue_fraction > 0.0
    assert estimate.beads.spill_ratio == pytest.approx(0.5, abs=0.10)
    assert estimate.beads.confidence > 0.5


def test_pour_estimates_visible_beads_when_the_kettle_hides_half_the_rim() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    view.ellipse((0.55, -0.07, 0.005), (0.043, 0.043), _CYAN)
    view.ellipse((0.55, -0.07, 0.085), (0.043, 0.043), _CYAN, inner_fraction=0.90)
    view.ellipse((0.56, 0.07, 0.085), (0.043, 0.043), _ORANGE, inner_fraction=0.90)
    view.ellipse((0.55, -0.07, 0.016), (0.031, 0.031), _BEAD_BLUE)
    view.panel(
        np.array([0.502, -0.063, 0.18]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        (0.048, 0.044),
        (80, 80, 80),
    )

    # A thin cyan highlight on the occluder is high above the cup lip.
    view.ellipse((0.55, -0.034, 0.181), (0.007, 0.003), (85, 134, 141))

    estimate = perceive_everyday(_observation(view.payload()), "S-F2", instruction="倒入青色杯。")

    assert estimate.target_cup_mouth_m == pytest.approx((0.55, -0.07, 0.085), abs=0.006)
    assert estimate.beads is not None
    assert estimate.beads.target_mouth_blue_fraction is not None
    assert estimate.beads.target_mouth_blue_fraction > 0.30
    assert estimate.beads.table_spill_blue_fraction == 0.0


def test_pour_picks_the_elongated_spout_over_a_larger_round_yellow_feature() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    view.ellipse((0.35, -0.04, 0.07), (0.012, 0.015), _GREEN)
    view.ellipse((0.44, 0.018, 0.09), (0.022, 0.005), _YELLOW)
    view.ellipse((0.52, -0.13, 0.27), (0.025, 0.025), _YELLOW)

    estimate = perceive_everyday(_observation(view.payload()), "S-F2", instruction="倒入青色杯。")

    assert estimate.kettle_spout_m == pytest.approx((0.459, 0.018, 0.09), abs=0.006)
    assert estimate.kettle_spout_direction == pytest.approx((1.0, 0.0, 0.0), abs=0.06)


def test_tracked_spout_uses_predicted_end_and_measured_roof() -> None:
    from bigsmall_harness.perception.everyday_contact import track_kettle_spout

    view = _TopView("right_wrist_rgb")
    normal = np.array([0.20, -0.24, 0.95])
    normal /= np.linalg.norm(normal)
    axis = np.array([-1.0, 0.16, 0.0])
    axis -= (axis @ normal) * normal
    axis /= np.linalg.norm(axis)
    center = np.array([0.48, 0.04, 0.145])
    view.panel(center, axis, np.cross(normal, axis), (0.021, 0.007), _YELLOW)
    view.ellipse((0.457, 0.079, 0.162), (0.018, 0.018), _YELLOW)
    observation = _observation(view.payload())
    expected = center + 0.018 * axis
    predicted = (float(expected[0]), float(expected[1]), float(expected[2]))

    tip, heading, roof = track_kettle_spout(observation, predicted_m=predicted)

    assert tip == pytest.approx(predicted, abs=0.005)
    assert heading == pytest.approx(axis, abs=0.08)
    assert roof == pytest.approx(normal, abs=0.04)
    assert track_kettle_spout(observation, predicted_m=(0.76, 0.12, 0.25)) == (None, None, None)


def test_pour_distinguishes_unavailable_spill_from_measured_empty_target() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    view.ellipse((0.50, -0.08, 0.080), (0.043, 0.043), _CYAN, inner_fraction=0.84)
    view.ellipse((0.50, 0.08, 0.080), (0.043, 0.043), _ORANGE, inner_fraction=0.84)
    observation = _observation(view.payload())
    ambiguous = perceive_everyday(observation, "S-F2", instruction="Pour into the cup.")
    cyan = perceive_everyday(observation, "S-F2", instruction="倒入青色水杯。")

    assert ambiguous.target_cup_mouth_m is None
    assert cyan.target_cup_color == "cyan"
    assert cyan.beads is not None
    assert cyan.beads.target_mouth_blue_fraction == 0.0
    assert cyan.beads.table_spill_blue_fraction == 0.0
    assert cyan.beads.spill_ratio is None


@pytest.mark.parametrize("free_id", ["slot_a", "slot_b"])
def test_socket_uses_visual_occupancy_and_signed_slot_order(free_id: str) -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    angle = math.radians(104)
    axis = np.array([math.cos(angle), math.sin(angle)])
    front = np.array([-axis[1], axis[0]])
    midpoint = np.array([0.60, 0.0])
    slots = {
        "slot_a": midpoint - 0.054 * axis,
        "slot_b": midpoint + 0.054 * axis,
    }
    stabilize = midpoint - 0.074 * axis - 0.046 * front
    views = [_TopView(), _TopView("right_wrist_rgb", 0.65, 0.11)]
    for view in views:
        view.ellipse((stabilize[0], stabilize[1], 0.031), (0.013, 0.010), _RED)
        view.ellipse((0.385, -0.02, 0.057), (0.028, 0.016), _GREEN, yaw=angle)
        cue = np.array([0.385, -0.02]) + 0.014 * axis
        view.ellipse((cue[0], cue[1], 0.058), (0.009, 0.004), _PURPLE, yaw=angle)
        # A wrist-side orange surface with a dark opening is visibly high above the strip.
        if view.camera_id == "right_wrist_rgb":
            view.ellipse((0.52, -0.02, 0.24), (0.027, 0.026), _AMBER, inner_fraction=0.62)
            view.ellipse((0.52, -0.02, 0.21), (0.014, 0.014), (24, 24, 24))
        for socket_id, where in slots.items():
            view.ellipse(
                (where[0], where[1], 0.032),
                (0.034, 0.024),
                _AMBER,
                yaw=angle,
                inner_fraction=0.62,
            )
            if socket_id == free_id:
                # The dark edges of the two openings are recessed.
                for hole in (where - 0.008 * axis, where + 0.008 * axis):
                    view.ellipse((hole[0], hole[1], 0.025), (0.008, 0.009), (26, 26, 26))
                view.ellipse((where[0], where[1], 0.034), (0.004, 0.004), _YELLOW)
            else:
                view.ellipse((where[0], where[1], 0.058), (0.023, 0.016), (155, 155, 155))

    estimate = perceive_everyday(
        _observation(*(view.payload() for view in views)),
        "S-F3b",
        instruction="Insert the green plug into the visibly free slot.",
    )
    assert estimate.free_socket_id == free_id
    assert estimate.free_socket_m == pytest.approx((*slots[free_id], 0.032), abs=0.005)
    assert estimate.free_socket_axis == pytest.approx((*axis, 0.0), abs=0.04)
    assert estimate.plug_center_m == pytest.approx((0.385, -0.02, 0.057), abs=0.005)
    assert estimate.plug_axis == pytest.approx((*axis, 0.0), abs=0.10)
    assert estimate.plug_yaw_rad == pytest.approx(angle, abs=0.10)
    assert {slot.socket_id: slot.occupancy for slot in estimate.socket_slots} == {
        name: "free" if name == free_id else "occupied" for name in slots
    }


def test_plug_uses_directional_top_patch_when_green_side_is_also_visible() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    angle = math.radians(24)
    axis = np.array([math.cos(angle), math.sin(angle), 0.0])
    lateral = np.cross([0.0, 0.0, 1.0], axis)
    normal = np.array([0.0, 0.0, 0.67]) + 0.742 * lateral
    normal /= np.linalg.norm(normal)
    across = np.cross(normal, axis)
    top_center = np.array([0.45, 0.11, 0.084])
    view.panel(top_center, axis, across, (0.022, 0.016), _GREEN)
    view.panel(top_center + 0.016 * across - 0.018 * normal, axis, normal, (0.022, 0.018), _GREEN)
    view.panel(
        top_center + 0.013 * axis + 0.0007 * normal,
        axis,
        across,
        (0.0065, 0.010),
        _PURPLE,
    )

    estimate = perceive_everyday(
        _observation(view.payload()), "S-F3", instruction="Pick up the green plug."
    )

    assert estimate.plug_center_m == pytest.approx(top_center, abs=0.004)
    assert estimate.plug_axis == pytest.approx(axis, abs=0.11)
    assert estimate.plug_top_normal == pytest.approx(normal, abs=0.12)


def test_close_wrist_uses_moka_center_to_refine_a_rgbd_free_collar() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView("right_wrist_rgb")
    view.ellipse((0.59, -0.07, 0.033), (0.012, 0.010), _RED)
    view.ellipse((0.54, -0.06, 0.032), (0.027, 0.029), _AMBER, inner_fraction=0.70)
    view.ellipse((0.54, 0.05, 0.032), (0.027, 0.029), _AMBER, inner_fraction=0.70)
    view.ellipse((0.54, 0.05, 0.058), (0.018, 0.019), (150, 150, 150))
    view.ellipse((0.536, -0.071, 0.021), (0.009, 0.007), (22, 22, 22))
    view.ellipse((0.536, -0.047, 0.021), (0.009, 0.007), (22, 22, 22))
    view.ellipse((0.545, -0.058, 0.034), (0.007, 0.007), _YELLOW)

    estimate = perceive_everyday(
        _observation(view.payload()), "S-F3", instruction="Insert into the free slot."
    )

    assert estimate.free_socket_id == "slot_a"
    assert estimate.free_socket_m == pytest.approx((0.545, -0.058, 0.032), abs=0.0025)


def test_missing_calibrated_camera_cannot_supply_geometry() -> None:
    from bigsmall_harness.perception.everyday_contact import perceive_everyday

    view = _TopView()
    view.ellipse((0.4, -0.06, 0.02), (0.03, 0.02), _AMBER)
    invalid = view.payload().model_copy(update={"intrinsics": (0.0, 0.0, 160.0, 120.0)})
    estimate = perceive_everyday(_observation(invalid), "S-F3", instruction="Insert plug.")

    assert estimate.camera_ids == ()
    assert estimate.confidence == 0.0
    assert estimate.free_socket_m is None
    assert estimate.free_socket_id is None
    assert estimate.socket_slots == ()
