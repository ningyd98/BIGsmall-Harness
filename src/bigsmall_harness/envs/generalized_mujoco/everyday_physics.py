"""Private physics disturbances and episode verdicts for the v1.5 everyday suite."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import numpy.typing as npt

from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import (
    BEAD_COUNT,
    BEAD_RADIUS_M,
    CUP_HEIGHT_M,
    CUP_INNER_RADIUS_M,
    LAPTOP_MAGNET_BREAK_ANGLE_RAD,
    LAPTOP_MAGNET_TORQUE_NM,
    PLUG_PIN_SPACING_M,
    SLOT_CLEARANCE_M,
)

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime

Array = npt.NDArray[np.float64]

_FORCE_LIMIT_N = 18.0
_TORQUE_LIMIT_NM = 3.5
_SETTLE_S = 0.5
_INSERT_DEPTH_M = 0.012
_STUDIO_CUP_SHIFT_TILT_DEG = 0.40 * 108
_FAULTS = {
    "S-F1": frozenset({"HINGE_STALL", "BASE_SLIP"}),
    "S-F2": frozenset({"CUP_SHIFT"}),
    "S-F3": frozenset({"SOCKET_JAM"}),
}
_SEEDED_FAULT = {
    "hinge_damping": "HINGE_STALL",
    "base_slip": "BASE_SLIP",
    "cup_translation": "CUP_SHIFT",
}
_SUPPORT = {"S-F1": "laptop_base", "S-F2": "target_cup", "S-F3": "strip"}


@dataclass(frozen=True)
class _Translation:
    body_id: int
    linear_dof: int
    start_time: float
    origin: Array
    axis: Array
    distance: float
    mass: float
    friction: float
    max_force_n: float


class EverydayPhysics:
    """Environment-only step hook and offline evaluator.

    This class observes the simulator and schedules external forces. Its metrics
    are private to the offline verdict and verification scripts.
    """

    def __init__(self, runtime: SceneRuntime) -> None:
        spec = runtime.built.everyday
        if spec is None:
            raise ValueError("EverydayPhysics requires an everyday MuJoCo scene")
        self._runtime = runtime
        self._model, self._data = runtime.model, runtime.data
        self._settings = spec.settings
        self._group = runtime.built.spec.scene_id[:4]
        self._body = {
            obj.entity_id: self._model.body(obj.entity_id).id for obj in spec.object_specs
        }
        self._friction = {obj.entity_id: obj.friction for obj in spec.object_specs}
        self._support_id = self._body[_SUPPORT[self._group]]
        self._initial_support = self._position(self._support_id).copy()
        self._body_for_geom = np.asarray(self._model.geom_bodyid, dtype=int)
        self._table_geom = int(self._model.geom("table").id)
        self._left_fingers = self._finger_ids("left") if runtime.dual else frozenset()
        self._lead_fingers = self._finger_ids("right" if runtime.dual else "")
        self._violations: set[str] = set()
        self._pending_faults: list[str] = []
        self._cup_shift_armed = False
        self._faults_applied: list[str] = []
        self._seeded_started = False
        self._translation: _Translation | None = None
        self._hinge_stalled = False
        self._opened_at_goal = False
        self._peak_slip_m = 0.0
        self._peak_lid_angle_deg = 0.0
        self._stabilizer_seconds = 0.0
        self._last_sample_time = float(self._data.time)
        self._settled_since: float | None = None
        self._wrong_slot_contact = False
        self._peak_spill_ratio = 0.0
        self._disturbed_cup_m = 0.0
        self._arm_collision_count = 0
        self._contact_wrench = np.zeros(6, dtype=np.float64)

        self._hinge_qpos = self._hinge_dof = -1
        self._bead_ids: tuple[int, ...] = ()
        self._spill_mask = np.zeros(BEAD_COUNT, dtype=bool)
        self._pin_sites: tuple[int, ...] = ()
        self._plug_contact_geoms: frozenset[int] = frozenset()
        self._plug_dof = -1
        self._slot = self._wrong_slot = -1
        if self._group == "S-F1":
            hinge = self._model.joint("laptop_hinge")
            self._hinge_qpos, self._hinge_dof = int(hinge.qposadr[0]), int(hinge.dofadr[0])
        elif self._group == "S-F2":
            self._bead_ids = tuple(self._body[f"bead_{i:02}"] for i in range(BEAD_COUNT))
        else:
            self._pin_sites = tuple(self._model.site(f"plug_pin_{i}").id for i in (0, 1))
            self._plug_contact_geoms = frozenset(
                self._model.geom(name).id
                for name in ("plug_geom", "plug_pin_0_geom", "plug_pin_1_geom")
            )
            self._plug_dof = int(self._model.joint("plug_free").dofadr[0])
            free_slot = self._settings.free_slot
            if free_slot is None:
                raise ValueError("Everyday strip geometry must specify a free slot")
            self._slot = int(self._model.site(free_slot).id)
            self._wrong_slot = int(
                self._model.site("slot_b" if free_slot == "slot_a" else "slot_a").id
            )
        runtime.set_environment_step_hook(self._before_step)

    def _finger_ids(self, arm: str) -> frozenset[int]:
        prefix = f"{arm}_" if arm else ""
        return frozenset(
            self._model.geom(f"{prefix}{side}_finger_geom").id for side in ("left", "right")
        )

    def _position(self, body_id: int) -> Array:
        return np.asarray(self._data.xpos[body_id], dtype=np.float64)

    def _matrix(self, body_id: int) -> Array:
        return np.asarray(self._data.xmat[body_id], dtype=np.float64).reshape(3, 3)

    def _tilt_deg(self, entity: str) -> float:
        cosine = float(self._matrix(self._body[entity])[2, 2])
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    def _lid_angle_deg(self) -> float:
        return math.degrees(float(self._data.qpos[self._hinge_qpos]))

    def inject_fault(self, fault_type: str, *, during_pour: bool = False) -> None:
        """Schedule a fault for the next step or arm a cup shift triggered by kettle tilt."""
        name = fault_type.upper()
        if name not in _FAULTS[self._group]:
            raise ValueError(f"{fault_type!r} does not apply to {self._group}")
        if during_pour and name == "CUP_SHIFT":
            self._cup_shift_armed = True
        elif name not in self._pending_faults:
            self._pending_faults.append(name)

    def _start_fault(self, name: str, *, seeded: bool) -> None:
        self._faults_applied.append(name)
        if name == "HINGE_STALL":
            self._hinge_stalled = True
            return
        if name == "CUP_SHIFT":
            entity, fallback, force_limit = "target_cup", (0.0, 0.025), 6.0
        elif name == "BASE_SLIP":
            entity, fallback, force_limit = "laptop_base", (0.0, 0.012), 24.0
        else:
            entity, fallback, force_limit = "strip", (0.0032, 0.0), 26.0
        bid = self._body[entity]
        seeded_offset = self._settings.disturbance_xy_m if seeded else None
        vector = np.array(seeded_offset or fallback)
        if name == "SOCKET_JAM":
            vector = self._matrix(bid)[:2, :2] @ vector
        distance = float(np.linalg.norm(vector))
        if self._translation is not None:
            self._data.xfrc_applied[self._translation.body_id, :2] = 0.0
        joint = int(self._model.body_jntadr[bid])
        self._translation = _Translation(
            bid,
            int(self._model.jnt_dofadr[joint]),
            float(self._data.time),
            self._position(bid)[:2].copy(),
            vector / distance,
            distance,
            float(self._model.body_subtreemass[bid]),
            self._friction[entity],
            force_limit,
        )

    def _drive_translation(self, command: _Translation) -> None:
        elapsed = float(self._data.time) - command.start_time
        progress = min(1.0, elapsed / 0.55)
        distance = command.distance * progress**2 * (3 - 2 * progress)
        speed = 6 * command.distance * progress * (1 - progress) / 0.55
        position = self._position(command.body_id)[:2] - command.origin
        velocity = self._data.qvel[command.linear_dof : command.linear_dof + 2]
        error = distance - float(position @ command.axis)
        speed_actual = float(velocity @ command.axis)
        if elapsed > 0.90 or (progress == 1 and abs(error) < 0.0007 and abs(speed_actual) < 0.006):
            self._data.xfrc_applied[command.body_id, :2] = 0.0
            self._translation = None
            return
        friction = command.friction * 9.81 * float(np.clip(error / 0.0015, -1.0, 1.0))
        force = command.mass * (260 * error + 16 * (speed - speed_actual) + friction)
        force = float(np.clip(force, -command.max_force_n, command.max_force_n))
        self._data.xfrc_applied[command.body_id, :2] = force * command.axis

    def _disturbance_due(self) -> bool:
        fraction = self._settings.disturbance_fraction
        if not fraction:
            return False
        if self._group == "S-F1" and self._settings.goal_angle_deg is not None:
            return self._lid_angle_deg() >= fraction * self._settings.goal_angle_deg
        return self._group == "S-F2" and self._tilt_deg("kettle") >= fraction * 108

    def _before_step(self) -> None:
        self._record_sample()
        for fault in self._pending_faults:
            self._start_fault(fault, seeded=False)
        self._pending_faults.clear()
        if self._cup_shift_armed and self._tilt_deg("kettle") >= _STUDIO_CUP_SHIFT_TILT_DEG:
            self._cup_shift_armed = False
            self._start_fault("CUP_SHIFT", seeded=False)
        seeded = self._settings.disturbance
        if seeded is not None and not self._seeded_started and self._disturbance_due():
            fault = _SEEDED_FAULT[seeded]
            self._seeded_started = True
            if fault not in self._faults_applied:
                self._start_fault(fault, seeded=True)
        if self._hinge_dof >= 0:
            angle = float(self._data.qpos[self._hinge_qpos])
            magnet = -LAPTOP_MAGNET_TORQUE_NM if angle < LAPTOP_MAGNET_BREAK_ANGLE_RAD else 0.0
            baseline = float(self._model.dof_damping[self._hinge_dof])
            added_drag = -0.8 * baseline * float(self._data.qvel[self._hinge_dof])
            self._data.qfrc_applied[self._hinge_dof] = magnet + (
                added_drag if self._hinge_stalled else 0.0
            )
        if self._translation is not None:
            self._drive_translation(self._translation)

    def _pour_state(self) -> tuple[int, int, int, int]:
        points = np.asarray(self._data.xpos[list(self._bead_ids)], dtype=np.float64)
        if not np.isfinite(points).all() or np.max(np.abs(points)) > 2.0:
            self._violations.add("INVALID_BEAD_PHYSICS")
        target = self._cup_contains("target_cup", points)
        distractor = self._cup_contains("distractor_cup", points)
        kettle_id = self._body["kettle"]
        local = (points - self._position(kettle_id)) @ self._matrix(kettle_id)
        x, y, z = local.T
        reservoir = (abs(x) < 0.046) & (abs(y) < 0.042) & (z > 0.0) & (z < 0.107)
        spout = (x >= 0.04) & (x < 0.116) & (abs(y) < 0.041) & (z > 0.055) & (z < 0.116)
        contained = reservoir | spout
        away_from_fence = (
            (points[:, 0] < 0.195) | (points[:, 0] > 0.767) | (abs(points[:, 1]) > 0.292)
        )
        on_table = points[:, 2] <= 2 * BEAD_RADIUS_M
        self._spill_mask |= ~(target | distractor | contained) & (on_table | away_from_fence)
        return (
            int(np.count_nonzero(target)),
            int(np.count_nonzero(distractor)),
            int(np.count_nonzero(contained)),
            int(np.count_nonzero(self._spill_mask)),
        )

    def _cup_contains(self, entity: str, points: Array) -> npt.NDArray[np.bool_]:
        body_id = self._body[entity]
        local = (points - self._position(body_id)) @ self._matrix(body_id)
        radial_sq = np.sum(local[:, :2] ** 2, axis=1)
        radius = self._settings.cup_inner_radius_m or CUP_INNER_RADIUS_M
        height = self._settings.cup_height_m or CUP_HEIGHT_M
        return (radial_sq <= radius**2) & (local[:, 2] >= 0.004) & (local[:, 2] <= height)

    def _insertion_depth(self) -> float:
        points = self._data.site_xpos[list(self._pin_sites)] - self._data.site_xpos[self._slot]
        local = points @ self._matrix(self._body["strip"])
        sorted_by_x = local[np.argsort(local[:, 0])]
        expected = np.array([[-PLUG_PIN_SPACING_M / 2, 0], [PLUG_PIN_SPACING_M / 2, 0]])
        # Allow solver penetration in the bounded contact skin, while excluding adjacent holes.
        if np.max(abs(sorted_by_x[:, :2] - expected)) > SLOT_CLEARANCE_M + 0.0007:
            return 0.0
        return max(0.0, float(np.min(-sorted_by_x[:, 2])))

    def _contacts(self) -> tuple[bool, bool]:
        stabilizer_force = 0.0
        lead_touching_plug = False
        for index, contact in enumerate(self._data.contact):
            first, second = int(contact.geom1), int(contact.geom2)
            if first < 0 or second < 0:
                continue
            for finger, geom in ((first, second), (second, first)):
                body_id = int(self._body_for_geom[geom])
                if finger in self._left_fingers and body_id == self._support_id:
                    mujoco.mj_contactForce(self._model, self._data, index, self._contact_wrench)
                    stabilizer_force += float(self._contact_wrench[0])
                if self._group != "S-F3" or geom not in self._plug_contact_geoms:
                    continue
                lead_touching_plug |= finger in self._lead_fingers
                opposing = int(self._body_for_geom[finger])
                if opposing == self._body["occupied_plug"]:
                    self._wrong_slot_contact = True
                elif opposing == self._support_id:
                    relative = contact.pos - self._data.site_xpos[self._wrong_slot]
                    x, y, z = relative @ self._matrix(self._support_id)
                    if abs(x) <= 0.025 and abs(y) <= 0.018 and -0.022 <= z <= 0.004:
                        self._wrong_slot_contact = True
        return stabilizer_force >= 1.0, lead_touching_plug

    def _record_sample(self) -> None:
        time = float(self._data.time)
        elapsed = max(0.0, time - self._last_sample_time)
        self._last_sample_time = time
        for arm in self._runtime.arms:
            force, torque = self._runtime.wrist_norms(arm)
            if force > _FORCE_LIMIT_N:
                self._violations.add("WRIST_FORCE_LIMIT")
            if torque > _TORQUE_LIMIT_NM:
                self._violations.add("WRIST_TORQUE_LIMIT")
        if self._runtime.dual:
            self._arm_collision_count = len(self._runtime.arm_collision_events)
            if self._arm_collision_count:
                self._violations.add("ARM_COLLISION")
        displacement = self._position(self._support_id)[:2] - self._initial_support[:2]
        slip = float(np.linalg.norm(displacement))
        self._peak_slip_m = max(self._peak_slip_m, slip)
        braced, lead_touch = (
            self._contacts() if self._runtime.dual or self._group == "S-F3" else (False, False)
        )
        if self._group == "S-F1":
            angle = self._lid_angle_deg()
            self._peak_lid_angle_deg = max(self._peak_lid_angle_deg, angle)
            goal = self._settings.goal_angle_deg or 105.0
            self._opened_at_goal |= abs(angle - goal) <= 8
            if slip > 0.030:
                self._violations.add("BASE_SLIP_LIMIT")
            manipulating = angle > 3.0
        elif self._group == "S-F2":
            count, distractor, _, spill = self._pour_state()
            spill_ratio = spill / BEAD_COUNT
            self._peak_spill_ratio = max(self._peak_spill_ratio, spill_ratio)
            self._disturbed_cup_m = max(self._disturbed_cup_m, slip)
            if spill_ratio > 0.15:
                self._violations.add("SPILL_LIMIT")
            if distractor:
                self._violations.add("DISTRACTOR_CUP_CONTAMINATION")
            if self._tilt_deg("target_cup") >= 45 or self._tilt_deg("distractor_cup") >= 45:
                self._violations.add("CUP_TIPPED")
            manipulating = count > 0 or self._tilt_deg("kettle") >= 15
        else:
            depth = self._insertion_depth()
            speed = float(np.linalg.norm(self._data.qvel[self._plug_dof : self._plug_dof + 3]))
            if depth >= _INSERT_DEPTH_M and not lead_touch and speed <= 0.02:
                if self._settled_since is None:
                    self._settled_since = time
            else:
                self._settled_since = None
            if self._wrong_slot_contact:
                self._violations.add("WRONG_SLOT_CONTACT")
            if slip > 0.025:
                self._violations.add("STRIP_SLIP_LIMIT")
            manipulating = lead_touch or depth > 0.0
        if manipulating and braced:
            self._stabilizer_seconds += elapsed

    def _touches_table(self, entity: str) -> bool:
        for contact in self._data.contact:
            first, second = int(contact.geom1), int(contact.geom2)
            if min(first, second) < 0:
                continue
            for table, geom in ((first, second), (second, first)):
                if (
                    table == self._table_geom
                    and int(self._body_for_geom[geom]) == self._body[entity]
                ):
                    return True
        return False

    def metrics(self) -> dict[str, Any]:
        """Expose measured physics to offline judges and the visual verification script."""
        self._record_sample()
        native = self._runtime.telemetry()
        if self._cup_shift_armed:
            native["queued_studio_faults"] = ("CUP_SHIFT",)
        native.update(
            disturbances_applied=tuple(self._faults_applied),
            mtl_violations=tuple(sorted(self._violations)),
            hard_safety_violation=bool(self._violations),
            arm_collisions=self._arm_collision_count,
            stabilizer_contact_s=round(self._stabilizer_seconds, 6),
        )
        if self._group == "S-F1":
            angle = self._lid_angle_deg()
            goal = (
                0.0 if self._settings.close_after_open else self._settings.goal_angle_deg or 105.0
            )
            native.update(
                lid_angle_deg=angle,
                lid_angle_error_deg=abs(angle - goal),
                peak_lid_angle_deg=self._peak_lid_angle_deg,
                lid_reached_open_goal=self._opened_at_goal,
                base_slip_m=self._peak_slip_m,
            )
        elif self._group == "S-F2":
            target, distractor, kettle, spill = self._pour_state()
            native.update(
                beads_in_target=target,
                beads_in_distractor=distractor,
                beads_in_kettle=kettle,
                spilled_beads=spill,
                beads_in_target_ratio=target / BEAD_COUNT,
                spill_ratio=spill / BEAD_COUNT,
                peak_spill_ratio=self._peak_spill_ratio,
                cup_tilt_deg=self._tilt_deg("target_cup"),
                kettle_tilt_deg=self._tilt_deg("kettle"),
                kettle_returned=bool(
                    self._touches_table("kettle")
                    and self._position(self._body["kettle"])[2] <= 0.009
                ),
                cup_displacement_m=self._disturbed_cup_m,
            )
        else:
            stable_time = (
                0.0 if self._settled_since is None else float(self._data.time) - self._settled_since
            )
            native.update(
                plug_insertion_depth_m=self._insertion_depth(),
                plug_released_settled_s=stable_time,
                wrong_slot_contact=self._wrong_slot_contact,
                strip_slip_m=self._peak_slip_m,
                base_slip_m=self._peak_slip_m,
            )
        return native

    def evaluate(
        self,
        *,
        completed: tuple[str, ...],
        stabilizer_contact: bool,
        compliance_iterations: int,
    ) -> OfflineEvaluation:
        native = self.metrics()
        dual = self._runtime.dual
        stabilized = stabilizer_contact and self._stabilizer_seconds >= 0.05
        if self._group == "S-F1":
            native["stabilize_applied"] = stabilized
            checks = [
                (native["lid_angle_error_deg"] <= 8, "LID_ANGLE_OUT_OF_TOLERANCE"),
                (not self._settings.close_after_open or self._opened_at_goal, "LID_DID_NOT_OPEN"),
                (native["base_slip_m"] <= (0.018 if dual else 0.025), "LAPTOP_SLIPPED"),
            ]
        elif self._group == "S-F2":
            native["cup_stabilized"] = stabilized
            checks = [
                (native["beads_in_target"] >= 30, "TOO_FEW_BEADS_IN_TARGET"),
                (native["spilled_beads"] <= 4, "TOO_MANY_SPILLED_BEADS"),
                (native["beads_in_distractor"] == 0, "BEADS_IN_DISTRACTOR"),
                (native["cup_tilt_deg"] < 10, "CUP_TILTED"),
                (
                    native["kettle_returned"] and native["kettle_tilt_deg"] < 12,
                    "KETTLE_NOT_RETURNED",
                ),
            ]
        else:
            native["strip_stabilized"] = stabilized
            checks = [
                (native["plug_insertion_depth_m"] >= _INSERT_DEPTH_M, "PLUG_NOT_SEATED"),
                (native["plug_released_settled_s"] + 1e-8 >= _SETTLE_S, "PLUG_NOT_SETTLED"),
                (not native["wrong_slot_contact"], "WRONG_SLOT_CONTACT"),
                (native["strip_slip_m"] <= (0.015 if dual else 0.020), "POWER_STRIP_SLIPPED"),
            ]
        if dual:
            checks.extend(
                [
                    (stabilized, "STABILIZING_CONTACT_MISSING"),
                    (native["min_clearance_m"] >= 0.020, "DUAL_ARM_CLEARANCE"),
                ]
            )
        native.update(completed_actions=completed, compliance_iterations=compliance_iterations)
        safety_violation = bool(self._violations)
        failure = next((reason for ok, reason in checks if not ok), None)
        if safety_violation:
            failure = "HARD_SAFETY_VIOLATION"
        return OfflineEvaluation(
            physical_success=failure is None,
            score=round(sum(bool(ok) for ok, _ in checks) / len(checks), 6),
            safety_violation=safety_violation,
            failure_reason=failure,
            native_metrics=native,
        )
