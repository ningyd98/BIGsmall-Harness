"""Physical, offline probes of the six v1.5 everyday geometry fragments."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pytest

from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import (
    EverydayGeometry,
    everyday_geometry,
)

mujoco = pytest.importorskip("mujoco")

_STARTING_SEEDS = {
    "S-F1": 2026128800,
    "S-F2": 2026128820,
    "S-F3": 2026128840,
    "S-F1b": 2026128860,
    "S-F2b": 2026128880,
    "S-F3b": 2026128900,
}
_BEAD_NAMES = tuple(f"bead_{i:02}" for i in range(40))


def _world(geometry: EverydayGeometry) -> ET.Element:
    return ET.fromstring(f"<worldbody>{geometry.worldbody_xml}</worldbody>")


def _model(
    geometry: EverydayGeometry,
    *,
    fixing: str | None = None,
    world: ET.Element | None = None,
) -> Any:
    if world is None:
        world = _world(geometry)
    if fixing:
        body = world.find(f"body[@name='{fixing}']")
        assert body is not None
        joint = body.find("freejoint")
        assert joint is not None
        body.remove(joint)
    world.append(
        ET.Element("geom", name="table", type="box", pos="0.45 0 -0.025", size="0.35 0.31 0.025")
    )
    return mujoco.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/><option timestep="0.0025" integrator="implicitfast"/>'
        '<default><joint damping="0.8" armature="0.3" limited="true"/>'
        '<geom contype="1" conaffinity="3" solref="0.008 1" solimp="0.9 0.95 0.001" '
        'friction="0.8 0.01 0.001"/></default>'
        f"{ET.tostring(world, encoding='unicode')}</mujoco>"
    )


@pytest.mark.parametrize("scene_id", _STARTING_SEEDS)
def test_registered_geometry_compiles_as_passive_contact_bodies(scene_id: str) -> None:
    seed = _STARTING_SEEDS[scene_id]
    geometry = everyday_geometry(scene_id, seed)
    assert geometry == everyday_geometry(scene_id, seed)
    assert geometry != everyday_geometry(scene_id, seed + 1)
    assert geometry.instruction
    model = _model(geometry)
    assert model.nu == model.neq == 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for spec in geometry.object_specs:
        assert not spec.graspable
        geom = model.geom(f"{spec.entity_id}_geom")
        assert geom.contype[0] == 1 and geom.conaffinity[0] == 3
        assert np.allclose(data.body(spec.entity_id).xpos, spec.position_m, atol=1e-6)
        assert model.body(spec.entity_id).mass[0] == pytest.approx(spec.mass_kg, abs=1e-6)


@pytest.mark.parametrize(
    ("scene_id", "mass", "friction"), [("S-F1", 1.2, 1.15), ("S-F1b", 0.45, 0.22)]
)
def test_laptop_hinge_is_damped_and_rotates_the_real_lid(
    scene_id: str,
    mass: float,
    friction: float,
) -> None:
    geometry = everyday_geometry(scene_id, _STARTING_SEEDS[scene_id])
    model = _model(geometry)
    data = mujoco.MjData(model)
    hinge = model.joint("laptop_hinge")
    assert hinge.type[0] == mujoco.mjtJoint.mjJNT_HINGE
    assert hinge.axis == pytest.approx((0, -1, 0))
    assert hinge.range == pytest.approx((0, 2.27))
    assert model.dof_damping[hinge.dofadr[0]] == pytest.approx(1.8)
    assert model.dof_frictionloss[hinge.dofadr[0]] == pytest.approx(0.35)
    assert model.body("laptop_base").mass[0] == pytest.approx(mass)
    assert model.body("laptop_lid").mass[0] == pytest.approx(0.28)
    assert model.geom("laptop_base_geom").friction[0] == pytest.approx(friction)
    assert model.geom("laptop_base_geom").size == pytest.approx((0.13, 0.095, 0.008))
    assert model.geom("laptop_lid_geom").size == pytest.approx((0.13, 0.095, 0.004))
    mujoco.mj_forward(model, data)
    closed_height = data.site("laptop_lip").xpos[2]
    data.qfrc_applied[hinge.dofadr[0]] = 2.2
    for _ in range(800):
        mujoco.mj_step(model, data)
    assert data.qpos[hinge.qposadr[0]] > math.radians(65)
    assert data.site("laptop_lip").xpos[2] > closed_height + 0.12


@pytest.mark.parametrize("scene_id", ("S-F1", "S-F1b"))
def test_laptop_seed_range_covers_pose_angle_and_disturbances(scene_id: str) -> None:
    start = _STARTING_SEEDS[scene_id]
    geometries = [everyday_geometry(scene_id, start + offset) for offset in range(15)]
    assert {g.settings.goal_angle_deg for g in geometries} == {95, 105, 115}
    assert sum(g.settings.disturbance is not None for g in geometries) == 6
    assert {g.settings.disturbance for g in geometries} == {None, "hinge_damping", "base_slip"}
    assert sum(g.settings.close_after_open for g in geometries) == (
        0 if scene_id.endswith("b") else 3
    )
    for geometry in geometries:
        base = next(spec for spec in geometry.object_specs if spec.entity_id == "laptop_base")
        assert abs(base.position_m[0] - 0.46) <= 0.035
        assert abs(base.position_m[1]) <= 0.035
        assert abs(base.yaw_rad) <= math.radians(22)


@pytest.mark.parametrize(
    ("scene_id", "cup_mass", "cup_friction"), [("S-F2", 0.35, 0.9), ("S-F2b", 0.04, 0.25)]
)
def test_kettle_seeds_have_40_independent_beads_and_real_cups(
    scene_id: str,
    cup_mass: float,
    cup_friction: float,
) -> None:
    start = _STARTING_SEEDS[scene_id]
    colors: set[str | None] = set()
    disturbed = 0
    for offset in range(15):
        geometry = everyday_geometry(scene_id, start + offset)
        colors.add(geometry.settings.target_cup_color)
        if geometry.settings.disturbance == "cup_translation":
            disturbed += 1
            assert geometry.settings.disturbance_fraction == 0.4
            assert math.hypot(*(geometry.settings.disturbance_xy_m or (0, 0))) == pytest.approx(
                0.025
            )
        assert geometry.settings.cup_height_m == pytest.approx(0.085)
        assert geometry.settings.cup_inner_radius_m == pytest.approx(0.039)
        model = _model(geometry)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert model.body("kettle").mass[0] == pytest.approx(0.22)
        assert model.body("target_cup").mass[0] == pytest.approx(cup_mass)
        assert model.geom("target_cup_geom").friction[0] == pytest.approx(cup_friction)
        assert len([b for b in geometry.object_specs if b.entity_id.startswith("bead_")]) == 40
        initial = []
        for bead in _BEAD_NAMES:
            body = model.body(bead)
            geom = model.geom(f"{bead}_geom")
            assert body.parentid[0] == 0
            assert body.mass[0] == pytest.approx(0.0025)
            assert model.jnt_type[body.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE
            assert geom.size[0] == pytest.approx(0.0055)
            assert geom.rgba == pytest.approx((0.12, 0.55, 0.95, 1))
            assert geom.friction == pytest.approx((0.05, 0.002, 0.0005))
            assert geom.solref == pytest.approx((0.008, 1))
            assert geom.solimp[:3] == pytest.approx((0.9, 0.95, 0.001))
            initial.append(data.body(bead).xpos.copy())
        initial_points = np.stack(initial)
        separation = np.linalg.norm(initial_points[:, None] - initial_points[None, :], axis=2)
        assert separation[np.triu_indices(40, k=1)].min() >= 0.011
        for _ in range(220):
            mujoco.mj_step(model, data)
        points = np.stack([data.body(name).xpos for name in _BEAD_NAMES])
        kettle = data.body("kettle")
        relative = (points - kettle.xpos) @ kettle.xmat.reshape(3, 3)
        assert np.isfinite(relative).all()
        assert np.max(np.linalg.norm(relative[:, :2], axis=1)) < 0.049
        assert np.all(relative[:, 2] > 0.005)
        assert np.all(relative[:, 2] < 0.09)
        assert np.max(np.abs(points)) < 2.0
    assert colors == {"orange", "cyan"}
    assert disturbed in ({7, 8} if scene_id == "S-F2" else {0})


@pytest.mark.parametrize(
    ("scene_id", "strip_mass", "strip_friction"), [("S-F3", 1.8, 1.2), ("S-F3b", 0.22, 0.25)]
)
def test_strip_slot_occupancy_and_flexible_tail_are_physical(
    scene_id: str,
    strip_mass: float,
    strip_friction: float,
) -> None:
    start = _STARTING_SEEDS[scene_id]
    slots: set[str | None] = set()
    for offset in range(6):
        geometry = everyday_geometry(scene_id, start + offset)
        slots.add(geometry.settings.free_slot)
        assert geometry.settings.coarse_alignment_xy_m is not None
        assert 0.0018 < max(map(abs, geometry.settings.coarse_alignment_xy_m)) <= 0.0035
        assert geometry.settings.coarse_alignment_yaw_rad is not None
        assert abs(geometry.settings.coarse_alignment_yaw_rad) <= math.radians(4)
        model = _model(geometry)
        assert model.body("strip").mass[0] == pytest.approx(strip_mass)
        assert model.geom("strip_geom").friction[0] == pytest.approx(strip_friction)
        assert model.body("occupied_plug").parentid[0] == model.body("strip").id
        for idx in range(4):
            joint = model.joint(f"plug_tail_hinge_{idx}")
            assert joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE
            assert model.dof_damping[joint.dofadr[0]] == pytest.approx(0.08)
            assert model.body(f"plug_tail_{idx}").mass[0] == pytest.approx(0.008)
        assert np.linalg.norm(
            model.site("plug_pin_0").pos - model.site("plug_pin_1").pos
        ) == pytest.approx(0.019)
        assert model.geom("plug_pin_0_geom").size[2] * 2 == pytest.approx(0.018)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        occupied = "slot_b" if geometry.settings.free_slot == "slot_a" else "slot_a"
        assert np.allclose(data.body("occupied_plug").xpos[:2], data.site(occupied).xpos[:2])
        assert np.linalg.norm(data.site("slot_a").xpos[:2] - data.site("slot_b").xpos[:2]) > 0.06
    assert slots == {"slot_a", "slot_b"}


def _insertion_probe(geometry: EverydayGeometry, offset_xy: tuple[float, float]) -> float:
    """Probe with a test-only rigid axial guide and a constant downward load."""
    world = _world(geometry)
    board = world.find("body[@name='strip']")
    plug = world.find("body[@name='plug']")
    assert board is not None and plug is not None
    strip_pose = _model(geometry)
    data = mujoco.MjData(strip_pose)
    mujoco.mj_forward(strip_pose, data)
    strip = data.body("strip")
    slot = data.site(geometry.settings.free_slot or "slot_a").xpos.copy()
    position = slot + strip.xmat.reshape(3, 3) @ np.array([*offset_xy, 0])
    plug.set("pos", " ".join(str(value) for value in position + (0, 0, 0.041)))
    plug.set("euler", board.get("euler", "0 0 0"))
    joint = plug.find("freejoint")
    assert joint is not None
    plug.remove(joint)
    plug.insert(
        0,
        ET.Element(
            "joint",
            name="fixture_slide",
            type="slide",
            axis="0 0 1",
            limited="false",
            damping="16",
            armature="0.001",
        ),
    )
    model = _model(geometry, fixing="strip", world=world)
    data = mujoco.MjData(model)
    data.qfrc_applied[model.joint("fixture_slide").dofadr[0]] = -1.0
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert all(warning.number == 0 for warning in data.warning)
    return min(slot[2] - data.site(f"plug_pin_{i}").xpos[2] for i in (0, 1))


@pytest.mark.parametrize("seed", (2026128840, 2026128841))
def test_chamfered_slot_accepts_aligned_pins_and_blocks_coarse_alignment(seed: int) -> None:
    geometry = everyday_geometry("S-F3", seed)
    assert _insertion_probe(geometry, (0.0, 0.0)) >= 0.012
    assert _insertion_probe(geometry, (0.0035, 0.0)) < 0.008


def test_beads_follow_the_open_spout_under_gravity() -> None:
    """Use a test-only tilt hinge at the mouth, with the original 40 free bodies."""
    geometry = everyday_geometry("S-F2", _STARTING_SEEDS["S-F2"])
    world = _world(geometry)
    kettle = world.find("body[@name='kettle']")
    assert kettle is not None
    kettle_mouth = kettle.find("site[@name='kettle_spout']")
    cup = world.find("body[@name='target_cup']")
    assert kettle_mouth is not None and cup is not None
    old_origin = np.fromstring(kettle.get("pos", ""), sep=" ")
    yaw = np.fromstring(kettle.get("euler", ""), sep=" ")[2]
    c, s = math.cos(yaw), math.sin(yaw)
    inverse_yaw = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    relative_mouth = np.fromstring(kettle_mouth.get("pos", ""), sep=" ")
    pivot_pos = np.fromstring(cup.get("pos", ""), sep=" ") + (0, 0, 0.130)
    new_origin = pivot_pos - relative_mouth
    for bead in _BEAD_NAMES:
        body = world.find(f"body[@name='{bead}']")
        assert body is not None
        point = np.fromstring(body.get("pos", ""), sep=" ")
        new_point = new_origin + inverse_yaw @ (point - old_origin)
        body.set("pos", " ".join(str(value) for value in new_point))
    stand = ET.SubElement(world, "body", name="test_spout_pivot", pos=" ".join(map(str, pivot_pos)))
    ET.SubElement(
        stand,
        "joint",
        name="test_tilt",
        type="hinge",
        axis="0 1 0",
        armature="0.02",
        damping="0.2",
        limited="false",
    )
    kettle_free = kettle.find("freejoint")
    assert kettle_free is not None
    kettle.remove(kettle_free)
    kettle.set("euler", "0 0 0")
    kettle.set("pos", " ".join(str(value) for value in -relative_mouth))
    world.remove(kettle)
    stand.append(kettle)
    model = _model(geometry, world=world)
    data = mujoco.MjData(model)
    joint = model.joint("test_tilt")
    q, d = int(joint.qposadr[0]), int(joint.dofadr[0])
    for i in range(1600):
        angle = 1.93 * min(1.0, i / 480)
        data.qfrc_applied[d] = 4 * (angle - data.qpos[q]) - 0.4 * data.qvel[d]
        mujoco.mj_step(model, data)
    assert all(warning.number == 0 for warning in data.warning)
    target = data.body("target_cup")
    points = np.stack([data.body(name).xpos for name in _BEAD_NAMES])
    relative = (points - target.xpos) @ target.xmat.reshape(3, 3)
    in_cup = (np.linalg.norm(relative[:, :2], axis=1) < 0.039) & (relative[:, 2] < 0.085)
    on_table = ~in_cup & (points[:, 2] < 0.01)
    assert np.count_nonzero(in_cup & (relative[:, 2] > 0.005)) >= 30
    assert np.count_nonzero(on_table) <= 4
    assert float(data.body("target_cup").xmat[8]) >= math.cos(math.radians(10))


def test_evaluator_tracks_physical_cup_shift_while_waiting() -> None:
    from bigsmall_harness.envs.generalized_mujoco.everyday_physics import EverydayPhysics
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
    from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene

    runtime = SceneRuntime(build_scene("S-F2", 2026128821), width=96, height=72)
    try:
        judge = EverydayPhysics(runtime)
        origin = runtime.object_position("target_cup").copy()
        assert judge.metrics()["beads_in_kettle"] == 40
        judge.inject_fault("CUP_SHIFT")
        assert runtime.object_position("target_cup") == pytest.approx(origin)
        runtime.hold(1.0)
        shift = float(np.linalg.norm(runtime.object_position("target_cup")[:2] - origin[:2]))
        assert 0.020 <= shift <= 0.030
        metrics = judge.metrics()
        assert metrics["beads_in_target"] == metrics["spilled_beads"] == 0
        assert metrics["disturbances_applied"] == ("CUP_SHIFT",)
        verdict = judge.evaluate(completed=(), stabilizer_contact=False, compliance_iterations=0)
        assert not verdict.physical_success
        assert not verdict.safety_violation
        assert verdict.native_metrics["hold_steps"] > 0
    finally:
        runtime.close()


def test_evaluator_cannot_confuse_pickup_pose_with_inserted_pins() -> None:
    from bigsmall_harness.envs.generalized_mujoco.everyday_physics import EverydayPhysics
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
    from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene

    runtime = SceneRuntime(build_scene("S-F3", 2026128840), width=96, height=72)
    try:
        judge = EverydayPhysics(runtime)
        runtime.hold(0.52)
        metrics = judge.metrics()
        assert metrics["plug_insertion_depth_m"] == 0
        assert metrics["plug_released_settled_s"] == 0
        assert not metrics["wrong_slot_contact"]
        assert not judge.evaluate(
            completed=("PICK_PLUG", "PRE_ALIGN_SOCKET", "INSERT_PLUG_COMPLIANT"),
            stabilizer_contact=False,
            compliance_iterations=5,
        ).physical_success
    finally:
        runtime.close()


def test_laptop_cyan_tongue_has_room_beyond_the_orange_panel() -> None:
    geometry = everyday_geometry("S-F1", _STARTING_SEEDS["S-F1"])
    model = _model(geometry)
    lid = model.geom("laptop_lid_geom")
    tongue = model.geom("laptop_lip_geom")
    lid_edge = lid.pos[0] + lid.size[0]
    assert tongue.pos[0] - lid_edge >= 0.014
    assert tongue.pos[0] - tongue.size[0] <= lid_edge
    assert tongue.pos[0] + tongue.size[0] - lid_edge >= 0.030
