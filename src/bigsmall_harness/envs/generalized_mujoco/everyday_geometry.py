"""Passive contact geometry and seed configuration for the v1.5 MuJoCo scenes.

This is an environment-side module. The settings and site IDs support reset,
physical disturbances, and offline judging. Online tasks receive the language
instruction and images from the normal scene builder and observation path.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from bigsmall_harness.schemas.scene_spec import SceneObjectSpec, SceneShape, object_color_rgba

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Color = tuple[float, float, float, float]
CupColor = Literal["orange", "cyan"]
Slot = Literal["slot_a", "slot_b"]
Disturbance = Literal["hinge_damping", "base_slip", "cup_translation"]

LAPTOP_MAGNET_BREAK_ANGLE_RAD = math.radians(6)
LAPTOP_MAGNET_TORQUE_NM = 0.45
CUP_INNER_RADIUS_M = 0.039
CUP_HEIGHT_M = 0.085
BEAD_RADIUS_M = 0.0055
BEAD_COUNT = 40
SLOT_CLEARANCE_M = 0.0018
SLOT_BEVEL_M = 0.002
PLUG_PIN_LENGTH_M = 0.018
PLUG_PIN_SPACING_M = 0.019

_BLUE_MARK = (0.09, 0.19, 0.96, 1.0)
_CYAN_MARK = (0.06, 0.81, 0.91, 1.0)
_GREEN_HANDLE = (0.05, 0.78, 0.26, 1.0)
_RED_PATCH = (0.96, 0.07, 0.08, 1.0)
_YELLOW_MARK = (0.99, 0.89, 0.04, 1.0)
_AMBER_COLLAR = (0.90, 0.32, 0.035, 1.0)
_PLUG_GREEN = (0.07, 0.77, 0.29, 1.0)
_PURPLE_MARK = (0.72, 0.12, 0.88, 1.0)
_BEAD_BLUE = (0.12, 0.55, 0.95, 1.0)
_DARK = (0.14, 0.16, 0.18, 1.0)
_GRAY = (0.42, 0.44, 0.46, 1.0)
_METAL = (0.67, 0.68, 0.71, 1.0)


@dataclass(frozen=True)
class EverydaySettings:
    """Private scene inputs and dimensions for disturbance and metric calculation."""

    goal_angle_deg: float | None = None
    close_after_open: bool = False
    lid_start_deg: float | None = None
    target_cup_color: CupColor | None = None
    free_slot: Slot | None = None
    disturbance: Disturbance | None = None
    disturbance_fraction: float | None = None
    disturbance_xy_m: Vec2 | None = None
    coarse_alignment_xy_m: Vec2 | None = None
    coarse_alignment_yaw_rad: float | None = None
    cup_inner_radius_m: float | None = None
    cup_height_m: float | None = None
    plug_pin_length_m: float | None = None
    slot_top_z_m: float | None = None


@dataclass(frozen=True)
class EverydayGeometry:
    """MJCF children for the tabletop worldbody and its associated declaration."""

    worldbody_xml: str
    object_specs: tuple[SceneObjectSpec, ...]
    instruction: str
    settings: EverydaySettings


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _geom(
    name: str,
    kind: str,
    pos: Vec3,
    size: tuple[float, ...],
    rgba: Color,
    *,
    mass: float = 0.0,
    friction: float = 0.6,
    collision: bool = True,
    priority: int = 0,
    angle: Vec3 = (0, 0, 0),
) -> str:
    contype, conaffinity = (1, 3) if collision else (0, 0)
    return (
        f'<geom name="{name}" type="{kind}" pos="{_fmt(pos)}" size="{_fmt(size)}" '
        f'euler="{_fmt(angle)}" rgba="{_fmt(rgba)}" mass="{mass:.9g}" '
        f'friction="{friction:.5g} 0.01 0.001" contype="{contype}" '
        f'conaffinity="{conaffinity}" priority="{priority}" group="1"/>'
    )


def _yaw_offset(origin: Vec3, yaw: float, local: Vec3) -> Vec3:
    x, y, z = local
    c, s = math.cos(yaw), math.sin(yaw)
    return (origin[0] + c * x - s * y, origin[1] + s * x + c * y, origin[2] + z)


def _body(name: str, pos: Vec3, yaw: float = 0.0, *, free: bool = False) -> str:
    joint = f'<freejoint name="{name}_free"/>' if free else ""
    return f'<body name="{name}" pos="{_fmt(pos)}" euler="0 0 {yaw:.9g}">{joint}'


def _site(name: str, pos: Vec3) -> str:
    return f'<site name="{name}" pos="{_fmt(pos)}" size="0.001" rgba="0 0 0 0" group="5"/>'


def _object(
    name: str,
    label: str,
    color: str,
    shape: SceneShape,
    half_size: Vec3,
    position: Vec3,
    mass: float,
    friction: float,
    yaw: float = 0.0,
    *,
    movable: bool = True,
) -> SceneObjectSpec:
    return SceneObjectSpec(
        entity_id=name,
        label=label,
        color=color,
        shape=shape,
        size_m=half_size,
        position_m=position,
        yaw_rad=yaw,
        mass_kg=mass,
        friction=friction,
        graspable=False,
        movable=movable,
    )


def _laptop(seed: int, rng: random.Random, dual: bool) -> EverydayGeometry:
    base_mass, friction = (0.45, 0.22) if dual else (1.2, 1.15)
    feet_mass = 0.0 if dual else 0.016
    base_pos = (
        0.46 + rng.uniform(-0.035, 0.035),
        rng.uniform(-0.035, 0.035),
        0.0085 if dual else 0.0105,
    )
    yaw = math.radians(rng.uniform(-22, 22))
    pivot = (-0.13, 0.0, 0.0135)
    base_half = (0.13, 0.095, 0.008)
    lid_half = (0.13, 0.095, 0.004)
    rest_x, rest_y = (0.088, -0.118) if dual else (0.073, -0.102)
    mark_y = -0.131 if dual else -0.108
    lines = [
        _body("laptop_base", base_pos, yaw, free=True),
        _geom(
            "laptop_base_geom",
            "box",
            (0, 0, 0),
            base_half,
            _DARK,
            mass=base_mass - feet_mass - 0.034,
            friction=friction,
            priority=1,
        ),
        # The projecting lip of the palm rest remains accessible with the screen shut.
        _geom(
            "laptop_palm_rest",
            "box",
            (rest_x, rest_y, 0.001 if dual else 0.0005),
            (0.026, 0.027, 0.007) if dual else (0.026, 0.021, 0.0075),
            _DARK,
            mass=0.018,
            friction=1.15 if dual else friction,
        ),
        _geom(
            "laptop_palm_marker",
            "box",
            (rest_x, mark_y, 0.0082),
            (0.021, 0.010, 0.0003) if dual else (0.023, 0.013, 0.0003),
            _RED_PATCH,
            collision=False,
        ),
        _site("laptop_stabilize", (rest_x, mark_y, 0.008)),
    ]
    if not dual:
        for index, (foot_x, foot_y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            lines.append(
                _geom(
                    f"laptop_rubber_foot_{index}",
                    "box",
                    (0.105 * foot_x, 0.075 * foot_y, -0.0085),
                    (0.018, 0.013, 0.0015),
                    _GRAY,
                    mass=0.004,
                    friction=friction,
                    priority=1,
                )
            )
    for index, side in enumerate((-1, 1)):
        lines.extend(
            [
                _geom(
                    f"laptop_hinge_ear_{index}",
                    "box",
                    (-0.126, 0.100 * side, 0.0045),
                    (0.011, 0.021, 0.0035),
                    _DARK,
                    mass=0.008,
                    friction=friction,
                ),
                _geom(
                    f"laptop_hinge_mark_{index}",
                    "cylinder",
                    (-0.13, 0.109 * side, 0.0117),
                    (0.009, 0.0018),
                    _BLUE_MARK,
                    collision=False,
                ),
            ]
        )
    lines.extend(
        [
            _body("laptop_lid", pivot),
            '<joint name="laptop_hinge" type="hinge" axis="0 -1 0" range="0 2.27" '
            'limited="true" armature="0" damping="1.8" frictionloss="0.35"/>',
            _geom(
                "laptop_lid_geom",
                "box",
                (0.13, 0, 0),
                lid_half,
                object_color_rgba("orange"),
                mass=0.268,
                friction=0.8,
            ),
            _geom(
                "laptop_lip_geom",
                "box",
                (0.275, 0.025, 0.0008),
                (0.017, 0.027, 0.005),
                _CYAN_MARK,
                mass=0.012,
                friction=1.5 if dual else 1.1,
            ),
            _site("laptop_lip", (0.275, 0.025, 0.0008)),
            "</body>",
            "</body>",
        ]
    )
    objects = (
        _object(
            "laptop_base",
            "笔记本底座",
            "gray",
            "laptop_base",
            base_half,
            base_pos,
            base_mass,
            friction,
            yaw,
        ),
        _object(
            "laptop_lid",
            "笔记本橙色盖板",
            "orange",
            "laptop_lid",
            lid_half,
            _yaw_offset(base_pos, yaw, pivot),
            0.28,
            0.8,
            yaw,
        ),
    )
    goal_angle = (95, 105, 115)[seed % 3]
    close = not dual and seed % 5 == 4
    disturbance: Disturbance | None = None
    displacement = None
    if seed % 5 in (0, 1):
        disturbance = "hinge_damping" if seed % 5 == 0 else "base_slip"
        if disturbance == "base_slip":
            displacement = (0.0, 0.012 if (seed // 5) % 2 else -0.012)
    instruction = f"夹住青色唇边，将笔记本盖板翻开到约 {goal_angle} 度。"
    if dual:
        instruction = f"左臂压稳底座左侧的红色掌托。右臂{instruction}随后松开左臂。"
    if close:
        instruction += "翻开后沿铰链缓慢合上。"
    settings = EverydaySettings(
        goal_angle_deg=goal_angle,
        close_after_open=close,
        lid_start_deg=0.0,
        disturbance=disturbance,
        disturbance_fraction=0.45 if disturbance else None,
        disturbance_xy_m=displacement,
    )
    return EverydayGeometry("\n".join(lines), objects, instruction, settings)


def _kettle(position: Vec3, yaw: float) -> list[str]:
    cover: Color = (0.58, 0.14, 0.65, 0.74)
    spout: Color = (0.30, 0.33, 0.35, 1.0)

    def capture_face(name: str, pos: Vec3, size: Vec3, mass: float) -> str:
        # Finite-width rubber faces resist twist as well as sliding against the fingers.
        return (
            f'<geom name="{name}" type="box" pos="{_fmt(pos)}" size="{_fmt(size)}" '
            f'rgba="{_fmt(_GREEN_HANDLE)}" mass="{mass}" condim="4" '
            'friction="1.25 0.018 0.001" contype="1" conaffinity="3" group="1"/>'
        )

    return [
        _body("kettle", position, yaw, free=True),
        _geom(
            "kettle_geom",
            "box",
            (0, 0, 0.003),
            (0.046, 0.041, 0.003),
            _DARK,
            mass=0.063,
            friction=0.7,
        ),
        _geom(
            "kettle_rear_wall", "box", (-0.043, 0, 0.053), (0.003, 0.041, 0.050), _DARK, mass=0.026
        ),
        _geom(
            "kettle_wall_left", "box", (0, -0.039, 0.053), (0.044, 0.003, 0.050), _DARK, mass=0.027
        ),
        _geom(
            "kettle_wall_right", "box", (0, 0.039, 0.053), (0.044, 0.003, 0.050), _DARK, mass=0.027
        ),
        _geom(
            "kettle_front_wall", "box", (0.043, 0, 0.035), (0.003, 0.039, 0.030), _DARK, mass=0.017
        ),
        _geom("kettle_cover", "box", (-0.001, 0, 0.104), (0.045, 0.042, 0.002), cover, mass=0.022),
        # A raised reservoir lip retains the beads until the spout points down.
        # The spout floor starts outside the lip so it cannot trap beads beneath it.
        _geom(
            "kettle_spout_floor",
            "box",
            (0.079, 0, 0.074),
            (0.035, 0.041, 0.003),
            spout,
            mass=0.013,
            angle=(0, -0.23, 0),
        ),
        _geom(
            "kettle_spout_wall_left",
            "box",
            (0.077, -0.032, 0.089),
            (0.037, 0.0035, 0.025),
            spout,
            mass=0.004,
            angle=(0, 0, 0.18),
        ),
        _geom(
            "kettle_spout_wall_right",
            "box",
            (0.077, 0.032, 0.089),
            (0.037, 0.0035, 0.025),
            spout,
            mass=0.004,
            angle=(0, 0, -0.18),
        ),
        _geom(
            "kettle_spout_roof", "box", (0.076, 0, 0.112), (0.036, 0.039, 0.002), spout, mass=0.004
        ),
        _geom(
            "kettle_spout_mark",
            "box",
            (0.094, 0, 0.11425),
            (0.018, 0.005, 0.0003),
            _YELLOW_MARK,
            collision=False,
        ),
        capture_face("kettle_handle_geom", (-0.014, 0.073, 0.057), (0.014, 0.008, 0.039), 0.003),
        capture_face(
            "kettle_handle_upper_ridge", (-0.014, 0.073, 0.094), (0.019, 0.009, 0.002), 0.002
        ),
        capture_face(
            "kettle_handle_lower_ridge", (-0.014, 0.073, 0.063), (0.019, 0.009, 0.002), 0.002
        ),
        _geom(
            "kettle_handle_joint_high",
            "box",
            (-0.014, 0.055, 0.089),
            (0.014, 0.018, 0.006),
            _GREEN_HANDLE,
            mass=0.003,
        ),
        _geom(
            "kettle_handle_joint_low",
            "box",
            (-0.014, 0.055, 0.025),
            (0.014, 0.018, 0.006),
            _GREEN_HANDLE,
            mass=0.003,
        ),
        _site("kettle_handle", (-0.014, 0.073, 0.057)),
        _site("kettle_spout", (0.111, 0, 0.097)),
        "</body>",
    ]


def _cup(
    name: str,
    pos: Vec3,
    color: CupColor,
    mass: float,
    friction: float,
    dual: bool,
) -> list[str]:
    wall_count = 16
    wall_half_thickness = 0.0018
    wall_radius = CUP_INNER_RADIUS_M + wall_half_thickness
    outer_radius = wall_radius + wall_half_thickness
    wall_half_length = outer_radius * math.tan(math.pi / wall_count) + 0.0001
    floor_thickness = 0.005
    wall_half_height = (CUP_HEIGHT_M - floor_thickness) / 2
    foot_mass = 0.0012 if dual else 0.0
    base_mass = mass * (0.28 if dual else 0.80) - foot_mass
    side_mass = (mass - base_mass - foot_mass) / wall_count
    rgba = object_color_rgba(color)
    lines = [
        _body(name, pos, free=True),
        _geom(
            f"{name}_geom",
            "cylinder",
            (0, 0, floor_thickness / 2),
            (outer_radius / math.cos(math.pi / wall_count), floor_thickness / 2),
            rgba,
            mass=base_mass,
            friction=friction,
            priority=1,
        ),
    ]
    for index in range(wall_count):
        angle = math.tau * index / wall_count
        center = (
            wall_radius * math.cos(angle),
            wall_radius * math.sin(angle),
            wall_half_height + floor_thickness,
        )
        lines.append(
            _geom(
                f"{name}_wall_{index:02}",
                "box",
                center,
                (wall_half_thickness, wall_half_length, wall_half_height),
                rgba,
                mass=side_mass,
                friction=friction,
                angle=(0, 0, angle),
            )
        )
    if dual:
        lines.extend(
            [
                _geom(
                    f"{name}_foot",
                    "box",
                    (0, -0.058, 0.0025),
                    (0.017, 0.022, 0.0025),
                    rgba,
                    mass=foot_mass,
                    friction=friction,
                    priority=1,
                ),
                _geom(
                    f"{name}_foot_mark",
                    "box",
                    (0, -0.071, 0.0053),
                    (0.013, 0.006, 0.0003),
                    _RED_PATCH,
                    collision=False,
                ),
            ]
        )
    rim_site = "cup_stabilize" if name == "target_cup" else "distractor_cup_stabilize"
    lines.extend([_site(rim_site, (0, -0.071 if dual else -0.039, 0.005)), "</body>"])
    return lines


def _beads(
    kettle_pos: Vec3, yaw: float, rng: random.Random
) -> tuple[list[str], list[SceneObjectSpec]]:
    lines = []
    objects = []
    for index in range(BEAD_COUNT):
        layer, row_and_col = divmod(index, 20)
        row, col = divmod(row_and_col, 4)
        spacing = 0.0124
        position = _yaw_offset(
            kettle_pos,
            yaw,
            (
                -0.0142 + (col - 1.5) * spacing + rng.uniform(-0.00035, 0.00035),
                (row - 2) * spacing + rng.uniform(-0.00035, 0.00035),
                0.014 + layer * spacing + rng.uniform(-0.00035, 0.00035),
            ),
        )
        name = f"bead_{index:02}"
        lines.extend(
            [
                _body(name, position, free=True),
                f'<geom name="{name}_geom" type="sphere" size="{BEAD_RADIUS_M}" mass="0.0025" '
                f'rgba="{_fmt(_BEAD_BLUE)}" friction="0.05 0.002 0.0005" solref="0.008 1" '
                'solimp="0.9 0.95 0.001" priority="2" contype="1" conaffinity="3" group="1"/>',
                "</body>",
            ]
        )
        objects.append(
            _object(name, "蓝色液珠", "blue", "bead", (BEAD_RADIUS_M,) * 3, position, 0.0025, 0.05)
        )
    return lines, objects


def _pour(seed: int, rng: random.Random, dual: bool) -> EverydayGeometry:
    mass, friction = (0.04, 0.25) if dual else (0.35, 0.9)
    kettle_pos = (0.46 + rng.uniform(-0.018, 0.018), 0.15 + rng.uniform(-0.016, 0.016), 0.001)
    kettle_yaw = math.radians(rng.uniform(-12, 12))
    target_pos = (0.57 + rng.uniform(-0.020, 0.020), -0.052 + rng.uniform(-0.016, 0.016), 0.001)
    distractor_pos = (0.60 + rng.uniform(-0.018, 0.018), -0.192 + rng.uniform(-0.012, 0.012), 0.001)
    color: CupColor = "orange" if (seed // 2) % 2 else "cyan"
    distractor_color: CupColor = "cyan" if color == "orange" else "orange"
    lines = _kettle(kettle_pos, kettle_yaw)
    lines.extend(_cup("target_cup", target_pos, color, mass, friction, dual))
    lines.extend(_cup("distractor_cup", distractor_pos, distractor_color, mass, friction, dual))
    bead_lines, beads = _beads(kettle_pos, kettle_yaw, rng)
    lines.extend(bead_lines)
    for label, x, y, half_x, half_y in (
        ("near", 0.204, 0, 0.004, 0.287),
        ("far", 0.758, 0, 0.004, 0.287),
        ("left", 0.481, -0.283, 0.277, 0.004),
        ("right", 0.481, 0.283, 0.277, 0.004),
    ):
        lines.append(
            _geom(
                f"bead_catch_{label}",
                "box",
                (x, y, 0.012),
                (half_x, half_y, 0.012),
                (0.55, 0.57, 0.60, 0.55),
                friction=0.6,
            )
        )
    cup_half = (0.0435, 0.0435, CUP_HEIGHT_M / 2)
    objects = (
        _object(
            "kettle",
            "带绿把手的水壶",
            "gray",
            "kettle",
            (0.079, 0.062, 0.055),
            kettle_pos,
            0.22,
            0.7,
            kettle_yaw,
        ),
        _object("target_cup", "目标水杯", color, "cup", cup_half, target_pos, mass, friction),
        _object(
            "distractor_cup",
            "水杯",
            distractor_color,
            "cup",
            cup_half,
            distractor_pos,
            mass,
            friction,
        ),
        *beads,
    )
    shifted = not dual and seed % 2 == 0
    color_zh = "橙" if color == "orange" else "青"
    instruction = f"握住水壶的绿色把手，将蓝色液珠倒入{color_zh}色杯内，随后把水壶放回桌面。"
    if dual:
        instruction = f"左臂扶稳{color_zh}色杯，右臂{instruction}最后松开左臂。"
    settings = EverydaySettings(
        target_cup_color=color,
        disturbance="cup_translation" if shifted else None,
        disturbance_fraction=0.40 if shifted else None,
        disturbance_xy_m=(0.0, -0.025 if (seed // 2) % 2 else 0.025) if shifted else None,
        cup_inner_radius_m=CUP_INNER_RADIUS_M,
        cup_height_m=CUP_HEIGHT_M,
    )
    return EverydayGeometry("\n".join(lines), objects, instruction, settings)


_STRIP_HALF = (0.11, 0.04, 0.016)
_STRIP_FLOOR_TOP = -0.009
_PIN_HALF_X = 0.0015
_PIN_HALF_Y = 0.0020
_THROAT_HALF_X = _PIN_HALF_X + SLOT_CLEARANCE_M
_THROAT_HALF_Y = _PIN_HALF_Y + SLOT_CLEARANCE_M
_MOUTH_HALF_X = _THROAT_HALF_X + SLOT_BEVEL_M
_MOUTH_HALF_Y = _THROAT_HALF_Y + SLOT_BEVEL_M
_SOCKET_CENTERS: tuple[tuple[Slot, float], ...] = (("slot_a", -0.024), ("slot_b", 0.050))
_PLUG_HALF = (0.022, 0.016, 0.018)


def _deck_box(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    rgba: Color,
) -> str:
    return _geom(
        name,
        "box",
        ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
        ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2),
        rgba,
        friction=0.45,
    )


def _prong_centers(socket_x: float) -> tuple[float, float]:
    return (socket_x - PLUG_PIN_SPACING_M / 2, socket_x + PLUG_PIN_SPACING_M / 2)


def _chamfer(name: str, pin_x: float) -> list[str]:
    """Four slanted face boxes form the collision opening of each rectangular throat."""
    lines = []
    thick = 0.0014
    inset = thick / math.sqrt(2)
    slope_len = SLOT_BEVEL_M / math.sqrt(2)
    surface_z = _STRIP_HALF[2] - SLOT_BEVEL_M / 2 - inset
    for label, sign in (("minus", -1), ("plus", 1)):
        x = pin_x + sign * (_THROAT_HALF_X + SLOT_BEVEL_M / 2 + inset)
        y = sign * (_THROAT_HALF_Y + SLOT_BEVEL_M / 2 + inset)
        lines.extend(
            [
                _geom(
                    f"{name}_bevel_x_{label}",
                    "box",
                    (x, 0, surface_z),
                    (thick, _MOUTH_HALF_Y, slope_len),
                    _DARK,
                    friction=0.45,
                    angle=(0, sign * math.pi / 4, 0),
                ),
                _geom(
                    f"{name}_bevel_y_{label}",
                    "box",
                    (pin_x, y, surface_z),
                    (_MOUTH_HALF_X, thick, slope_len),
                    _DARK,
                    friction=0.45,
                    angle=(-sign * math.pi / 4, 0, 0),
                ),
            ]
        )
    return lines


def _strip_deck() -> list[str]:
    strip_x, strip_y, top = _STRIP_HALF
    throat_top = top - SLOT_BEVEL_M
    lines = []
    # The lower layer has four separate narrow through passages down to the strip floor.
    cursor = -strip_x
    for slot, x in _SOCKET_CENTERS:
        for index, pin_x in enumerate(_prong_centers(x)):
            tag = f"{slot}_{index}"
            lines.append(
                _deck_box(
                    f"{tag}_throat_web",
                    cursor,
                    pin_x - _THROAT_HALF_X,
                    -_THROAT_HALF_Y,
                    _THROAT_HALF_Y,
                    _STRIP_FLOOR_TOP,
                    throat_top,
                    _DARK,
                )
            )
            lines.extend(_chamfer(tag, pin_x))
            cursor = pin_x + _THROAT_HALF_X
    lines.extend(
        [
            _deck_box(
                "strip_throat_end",
                cursor,
                strip_x,
                -_THROAT_HALF_Y,
                _THROAT_HALF_Y,
                _STRIP_FLOOR_TOP,
                throat_top,
                _DARK,
            ),
            _deck_box(
                "strip_throat_left",
                -strip_x,
                strip_x,
                -strip_y,
                -_THROAT_HALF_Y,
                _STRIP_FLOOR_TOP,
                throat_top,
                _DARK,
            ),
            _deck_box(
                "strip_throat_right",
                -strip_x,
                strip_x,
                _THROAT_HALF_Y,
                strip_y,
                _STRIP_FLOOR_TOP,
                throat_top,
                _DARK,
            ),
        ]
    )
    # The top skin has matching wider apertures. Its amber faces are the physical collars.
    cursor = -strip_x
    collar_x, collar_y = 0.031, 0.023
    for slot, x in _SOCKET_CENTERS:
        left, right = x - collar_x, x + collar_x
        lines.extend(
            [
                _deck_box(f"{slot}_deck", cursor, left, -strip_y, strip_y, throat_top, top, _GRAY),
                _deck_box(
                    f"{slot}_outer_left", left, right, -strip_y, -collar_y, throat_top, top, _GRAY
                ),
                _deck_box(
                    f"{slot}_outer_right", left, right, collar_y, strip_y, throat_top, top, _GRAY
                ),
                _deck_box(
                    f"{slot}_collar_left",
                    left,
                    right,
                    -collar_y,
                    -_MOUTH_HALF_Y,
                    throat_top,
                    top,
                    _AMBER_COLLAR,
                ),
                _deck_box(
                    f"{slot}_collar_right",
                    left,
                    right,
                    _MOUTH_HALF_Y,
                    collar_y,
                    throat_top,
                    top,
                    _AMBER_COLLAR,
                ),
            ]
        )
        cursor = left
        for index, pin_x in enumerate(_prong_centers(x)):
            lines.append(
                _deck_box(
                    f"{slot}_collar_web_{index}",
                    cursor,
                    pin_x - _MOUTH_HALF_X,
                    -_MOUTH_HALF_Y,
                    _MOUTH_HALF_Y,
                    throat_top,
                    top,
                    _AMBER_COLLAR,
                )
            )
            cursor = pin_x + _MOUTH_HALF_X
        lines.extend(
            [
                _deck_box(
                    f"{slot}_collar_end",
                    cursor,
                    right,
                    -_MOUTH_HALF_Y,
                    _MOUTH_HALF_Y,
                    throat_top,
                    top,
                    _AMBER_COLLAR,
                ),
                _geom(
                    f"{slot}_alignment_mark",
                    "cylinder",
                    (x, 0, top + 0.00025),
                    (0.0023, 0.0003),
                    _YELLOW_MARK,
                    collision=False,
                ),
                _site(slot, (x, 0, top)),
            ]
        )
        cursor = right
    lines.append(
        _deck_box("strip_deck_end", cursor, strip_x, -strip_y, strip_y, throat_top, top, _GRAY)
    )
    return lines


def _plug_pins(name: str) -> list[str]:
    lines = []
    pin_center_z = -_PLUG_HALF[2] - PLUG_PIN_LENGTH_M / 2
    for index, x in enumerate(_prong_centers(0.0)):
        lines.append(
            _geom(
                f"{name}_pin_{index}_geom",
                "box",
                (x, 0, pin_center_z),
                (_PIN_HALF_X, _PIN_HALF_Y, PLUG_PIN_LENGTH_M / 2),
                _METAL,
                mass=0.006,
                friction=0.45,
            )
        )
        if name == "plug":
            lines.append(_site(f"plug_pin_{index}", (x, 0, -_PLUG_HALF[2] - PLUG_PIN_LENGTH_M)))
    return lines


def _plug(position: Vec3, yaw: float) -> list[str]:
    lines = [
        _body("plug", position, yaw, free=True),
        (
            f'<geom name="plug_geom" type="box" size="{_fmt(_PLUG_HALF)}" '
            f'rgba="{_fmt(_PLUG_GREEN)}" mass="0.082" '
            'condim="4" friction="2.1 0.02 0.001" contype="1" conaffinity="3" group="1"/>'
        ),
        # The side shoulders physically capture the fingertip pads during yawing.
        *(
            _geom(
                f"plug_grip_shoulder_{side}_{level}",
                "box",
                (-0.007 if level == "upper" else 0.0, side * 0.0180, height),
                (0.010 if level == "upper" else 0.017, 0.0030, 0.0020),
                _DARK,
                friction=2.1,
            )
            for side in (-1, 1)
            for level, height in (("lower", 0.0005), ("upper", 0.0270))
        ),
        _geom(
            "plug_alignment_mark",
            "box",
            (0.013, 0, 0.01825),
            (0.0065, 0.010, 0.0003),
            _PURPLE_MARK,
            collision=False,
        ),
        _geom(
            "plug_strain_relief",
            "box",
            (0, 0.022, -0.004),
            (0.004, 0.008, 0.004),
            _DARK,
            mass=0.006,
        ),
        _site("plug_grasp", (0, 0, 0.008)),
        *_plug_pins("plug"),
    ]
    for index in range(4):
        origin = (0, 0.029, -0.004) if index == 0 else (0, 0.020, 0)
        lines.extend(
            [
                _body(f"plug_tail_{index}", origin),
                f'<joint name="plug_tail_hinge_{index}" type="hinge" axis="1 0 0" '
                'range="-1.10 1.10" limited="true" armature="0.00001" damping="0.08"/>',
                _geom(
                    f"plug_tail_geom_{index}",
                    "capsule",
                    (0, 0.010, 0),
                    (0.0033, 0.010),
                    _DARK,
                    mass=0.008,
                    angle=(-math.pi / 2, 0, 0),
                ),
            ]
        )
    lines.extend(["</body>"] * 5)
    return lines


def _insert(seed: int, rng: random.Random, dual: bool) -> EverydayGeometry:
    mass, friction = (0.22, 0.25) if dual else (1.8, 1.2)
    strip_pos = (
        (0.495 if dual else 0.55) + rng.uniform(-0.024, 0.024),
        (-0.032 if dual else -0.054) + rng.uniform(-0.013, 0.013),
        0.0165,
    )
    yaw = math.pi / 2 + math.radians(rng.uniform(-18, 18))
    plug_pos = (0.49 + rng.uniform(-0.018, 0.018), 0.138 + rng.uniform(-0.020, 0.020), 0.0370)
    plug_yaw = math.radians(rng.uniform(-20, 20))
    free_index = seed % 2
    slot, _ = _SOCKET_CENTERS[free_index]
    _, occupied_x = _SOCKET_CENTERS[1 - free_index]
    occupied_pos = (occupied_x, 0.0, _STRIP_HALF[2] + _PLUG_HALF[2])
    support_x = -0.103 if dual else -0.095
    lines = [
        _body("strip", strip_pos, yaw, free=True),
        _geom(
            "strip_geom",
            "box",
            (0, 0, (_STRIP_FLOOR_TOP - _STRIP_HALF[2]) / 2),
            (_STRIP_HALF[0], _STRIP_HALF[1], (_STRIP_FLOOR_TOP + _STRIP_HALF[2]) / 2),
            _GRAY,
            mass=mass,
            friction=friction,
            priority=1,
        ),
        *_strip_deck(),
        _geom(
            "strip_stabilize_mark",
            "box",
            (support_x, -0.021, _STRIP_HALF[2] + 0.00025),
            (0.006 if dual else 0.012, 0.014, 0.0003),
            _RED_PATCH,
            collision=False,
        ),
        _site("strip_stabilize", (support_x, -0.021, _STRIP_HALF[2])),
        _body("occupied_plug", occupied_pos),
        _geom("occupied_plug_geom", "box", (0, 0, 0), _PLUG_HALF, _GRAY, mass=0.012, friction=0.8),
        *_plug_pins("occupied_plug"),
        "</body>",
        "</body>",
        *_plug(plug_pos, plug_yaw),
    ]
    objects = (
        _object(
            "strip",
            "双槽插线板",
            "gray",
            "power_strip",
            _STRIP_HALF,
            strip_pos,
            mass,
            friction,
            yaw,
        ),
        _object("plug", "绿色双脚插头", "green", "plug", _PLUG_HALF, plug_pos, 0.10, 1.2, plug_yaw),
        _object(
            "occupied_plug",
            "灰色占位插头",
            "gray",
            "plug",
            _PLUG_HALF,
            _yaw_offset(strip_pos, yaw, occupied_pos),
            0.024,
            0.8,
            yaw,
            movable=False,
        ),
    )
    coarse_x = rng.choice((-1, 1)) * rng.uniform(0.0025, 0.0035)
    instruction = "拿起绿色双脚插头，找出未被灰色插头占用的插孔，将双脚对准并插牢。"
    if dual:
        instruction = f"左臂按住插线板的红色区域。右臂{instruction}随后松开左臂。"
    settings = EverydaySettings(
        free_slot=slot,
        coarse_alignment_xy_m=(coarse_x, rng.uniform(-0.0035, 0.0035)),
        coarse_alignment_yaw_rad=math.radians(rng.uniform(-4, 4)),
        plug_pin_length_m=PLUG_PIN_LENGTH_M,
        slot_top_z_m=strip_pos[2] + _STRIP_HALF[2],
    )
    return EverydayGeometry("\n".join(lines), objects, instruction, settings)


def everyday_geometry(scene_id: str, seed: int) -> EverydayGeometry:
    """Return the deterministic passive geometry for one registered everyday scene."""
    rng = random.Random(seed)
    if scene_id in {"S-F1", "S-F1b"}:
        return _laptop(seed, rng, scene_id.endswith("b"))
    if scene_id in {"S-F2", "S-F2b"}:
        return _pour(seed, rng, scene_id.endswith("b"))
    if scene_id in {"S-F3", "S-F3b"}:
        return _insert(seed, rng, scene_id.endswith("b"))
    raise KeyError(f"unknown everyday scene {scene_id!r}")
