"""Everyday skill executor driven by RGB-D estimates and robot sensors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from bigsmall_harness.core.recovery import ActionNode, CompletedActionLedger
from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.contact_motion import (
    Quat,
    Vec3,
    axis_rotation,
    multiply_quaternions,
    orientation_from_axes,
    rotate_vector,
    signed_hinge_travel,
    unit,
    vector,
)
from bigsmall_harness.envs.generalized_mujoco.everyday_physics import EverydayPhysics
from bigsmall_harness.envs.generalized_mujoco.kinematics import DOWNWARD_QUAT, MotionResult
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.envs.generalized_mujoco.single_arm_suite import SuiteActionResult
from bigsmall_harness.perception.everyday_contact import EverydayPerception, perceive_everyday
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.skills.everyday_steps import everyday_route

UP: Vec3 = (0.0, 0.0, 1.0)
DOWN: Vec3 = (0.0, 0.0, -1.0)


def _raised(point: Vec3, distance: float) -> Vec3:
    return point[0], point[1], point[2] + distance


def _yaw_orientation(yaw: float) -> Quat:
    return multiply_quaternions(axis_rotation(UP, yaw), DOWNWARD_QUAT)


def _inverse(quat: Quat) -> Quat:
    w, x, y, z = quat
    return w, -x, -y, -z


@dataclass(frozen=True)
class _HingeReference:
    origin: Vec3
    axis: Vec3
    angle_deg: float
    grasp_tcp: Vec3
    lip: Vec3

    def angle_at(self, tcp: Vec3) -> float:
        origin = np.asarray(self.origin)
        travel = signed_hinge_travel(
            unit(self.axis), np.asarray(self.grasp_tcp) - origin, np.asarray(tcp) - origin
        )
        return self.angle_deg + math.degrees(travel)

    def lip_at(self, angle_deg: float, origin: Vec3, axis: Vec3) -> Vec3:
        turn = axis_rotation(axis, math.radians(angle_deg - self.angle_deg))
        return vector(np.asarray(origin) + rotate_vector(np.asarray(self.lip) - self.origin, turn))


class EverydayContactSuite:
    def __init__(
        self,
        runtime: SceneRuntime,
        *,
        instruction: str,
        enable_ft_shield: bool,
        enable_compliance: bool,
    ) -> None:
        self.runtime = runtime
        self.scene_id = runtime.built.spec.scene_id
        self.instruction = instruction
        self.motion = runtime.contact_motion
        self.motion.enable_ft_shield = enable_ft_shield
        self._judge = EverydayPhysics(runtime)
        self._enable_compliance = enable_compliance
        self._arm = "right" if runtime.dual else "single"
        self._frame: EverydayPerception | None = None
        self._socket_reference: EverydayPerception | None = None
        self._plug_reference: EverydayPerception | None = None
        self._observation: ObservationPayload | None = None
        self.observe_callback: Callable[[], ObservationPayload] | None = None
        self._ledger = CompletedActionLedger()
        route = everyday_route(self.scene_id, str(runtime.built.special.get("variant", "")))
        self._nodes = tuple(
            ActionNode(
                step_id=name.lower(),
                skill=name,
                irreversible=name in {"POUR_LIQUID", "INSERT_PLUG_COMPLIANT"},
                preconditions=(),
                effects=(name.lower() + "_completed",),
                depends_on=(route[index - 1].lower(),) if index else (),
            )
            for index, name in enumerate(route)
        )
        self._holding = False
        self._stabilizer_contact = False
        self._lid_reference: _HingeReference | None = None
        self._home_grasp: tuple[Vec3, Quat] | None = None
        self._support_point: Vec3 | None = None
        self._spout_offset: Vec3 | None = None
        self._spout_mark_local: Vec3 | None = None
        self._tilt_axis: Vec3 = (0.0, 1.0, 0.0)
        self._cup_target: Vec3 | None = None
        self._slot_entry: Vec3 | None = None
        self._slot_orientation: Quat | None = None
        self._slot_center: Vec3 | None = None
        self._plug_in_tool: tuple[Vec3, Quat] | None = None
        self._slot_look: Vec3 | None = None

    @property
    def completed(self) -> tuple[str, ...]:
        return tuple(node.skill for node in self._nodes if self._ledger.is_committed(node))

    def observe(self, observation: ObservationPayload) -> ObservationPayload:
        reference = self._lid_reference
        self._frame = perceive_everyday(
            observation,
            self.scene_id,
            instruction=self.instruction,
            hinge_reference=None if reference is None else (reference.origin, reference.axis),
        )
        if (
            self._socket_reference is None
            and not self._holding
            and self._frame.free_socket_id is not None
            and self._frame.free_socket_m is not None
            and self._frame.free_socket_axis is not None
        ):
            self._socket_reference = self._frame
        if (
            self._plug_reference is None
            and self._frame.plug_center_m is not None
            and self._frame.plug_top_normal is not None
            and self._frame.plug_axis is not None
        ):
            self._plug_reference = self._frame
        visual = asdict(self._frame)
        socket_reference = self._socket_reference
        if (
            socket_reference is not None
            and self._frame.free_socket_id is None
            and socket_reference.free_socket_m is not None
            and self._socket_match(
                self._frame, socket_reference.free_socket_id, socket_reference.free_socket_m
            )
            is not None
        ):
            visual["socket_reference"] = {
                "source": "earlier RGB-D observation",
                "free_socket_id": socket_reference.free_socket_id,
                "free_socket_m": socket_reference.free_socket_m,
                "socket_slots": [asdict(slot) for slot in socket_reference.socket_slots],
            }
        metadata = {**observation.metadata, "everyday_visual": visual}
        effects = {**observation.active_effects, "holding_object": self._holding}
        for node in self._nodes:
            effects[node.effects[0]] = self._ledger.is_committed(node)
        self._observation = observation.model_copy(
            update={
                "metadata": metadata,
                "active_effects": effects,
                "online_spill_ratio": (
                    self._frame.beads.spill_ratio
                    if self._frame.beads is not None and self._frame.beads.confidence >= 0.35
                    else None
                ),
            }
        )
        return self._observation

    def _refresh(self) -> EverydayPerception:
        if self.observe_callback is not None:
            self.observe_callback()
        if self._frame is None:
            raise RuntimeError("no calibrated everyday observation")
        return self._frame

    def execute(self, action: ActionPayload) -> SuiteActionResult:
        name = (action.skill_name or "").upper()
        remaining = tuple(node for node in self._nodes if not self._ledger.is_committed(node))
        if not remaining or remaining[0].skill != name:
            return SuiteActionResult(False, "skill out of sequence", "UNEXPECTED_ATOMIC_SKILL")
        if self._observation is None:
            return SuiteActionResult(False, "missing online observation", "NO_VISUAL_EVIDENCE")
        arm = "left" if name in {"STABILIZE_BASE", "RELEASE_STABILIZE"} else self._arm
        if (action.arm or action.params.get("arm")) not in (None, arm):
            return SuiteActionResult(False, "incorrect arm", "WRONG_ARM")
        handlers: dict[str, Callable[[], MotionResult]] = {
            "STABILIZE_BASE": self._stabilize,
            "RELEASE_STABILIZE": self._release_stabilizer,
            "APPROACH_LIP": self._approach_lip,
            "HINGE_OPEN_ARC": lambda: self._hinge(action.params.get("target_angle_deg")),
            "HINGE_CLOSE_ARC": lambda: self._hinge(0.0),
            "GRASP_HANDLE": self._grasp_handle,
            "ALIGN_SPOUT": self._align_spout,
            "POUR_LIQUID": self._pour,
            "RETURN_VESSEL": self._return_vessel,
            "PICK_PLUG": self._pick_plug,
            "PRE_ALIGN_SOCKET": lambda: self._align_socket(action.params.get("slot")),
            "INSERT_PLUG_COMPLIANT": self._insert,
        }
        try:
            result = handlers[name]()
        except (ValueError, FloatingPointError):
            return SuiteActionResult(False, "invalid pose or visual evidence", "INVALID_GEOMETRY")
        if result.success:
            self._refresh()
            self._ledger.record_committed(
                remaining[0], self._observation.sim_time_s, self._observation.observation_id
            )
        return SuiteActionResult(
            result.success,
            name if result.success else f"{name}: {result.error_code}",
            error_code=result.error_code,
            done=result.success and len(remaining) == 1,
            details={
                "skill_name": name,
                "position_error_m": result.position_error_m,
                "orientation_error_deg": result.orientation_error_deg,
                "compliance_iterations": self.motion.compliance_iterations,
            },
        )

    def _grasp(
        self,
        point: Vec3,
        orientation: Quat,
        *,
        approach: Vec3 = UP,
        pinch_preload_m: float | None = None,
        opening_m: float = 0.08,
    ) -> MotionResult:
        self.runtime.arms[self._arm].set_gripper(opening_m)
        direction = unit(approach)
        staging = vector(np.asarray(point) + 0.16 * direction)
        if self.runtime.dual:
            outside = (staging[0], staging[1] + 0.085, max(0.24, staging[2]))
            result = self.motion.move_pose(self._arm, outside, orientation)
            if not result.success:
                return result
            result = self.motion.move_line(self._arm, staging, orientation)
        else:
            result = self.motion.move_pose(self._arm, staging, orientation)
        if not result.success:
            return result
        pregrasp = vector(np.asarray(point) + 0.05 * direction)
        early = self.motion.move_pose(self._arm, pregrasp, orientation)
        if not early.success:
            return early
        if self.runtime.dual:
            result = self.motion.move_line(self._arm, point, orientation)
        else:
            result = self.motion.move_pose(
                self._arm, point, orientation, position_tolerance_m=0.007
            )
        if not result.success:
            return result
        gripper = self.runtime.arms[self._arm]
        for width in np.linspace(opening_m - 0.002, 0.004, 42):
            gripper.set_gripper(float(width))
            _, block = self.motion.guarded_steps(8, 18.0, 3.5)
            if block is not None:
                return MotionResult(False, block)
            if pinch_preload_m is not None and gripper.gripper_width() - width >= pinch_preload_m:
                break
        if pinch_preload_m is not None:
            _, block = self.motion.guarded_steps(32, 18.0, 3.5)
            if block is not None:
                return MotionResult(False, block)
        self._holding = (
            gripper.gripper_has_load()
            if pinch_preload_m is not None
            else gripper.gripper_width() > 0.008
        )
        return MotionResult(self._holding, None if self._holding else "EMPTY_GRIP")

    def _stabilize(self) -> MotionResult:
        frame = self._refresh()
        marker = frame.stabilize_m
        if marker is None:
            return MotionResult(False, "STABILIZER_NOT_VISIBLE")
        self.runtime.close_gripper("left")
        rim_z = frame.target_cup_mouth_m[2] if frame.target_cup_mouth_m is not None else None
        orientation = DOWNWARD_QUAT
        if self.scene_id == "S-F3b":
            socket = self._socket_reference
            axis = frame.free_socket_axis if socket is None else socket.free_socket_axis
            if axis is not None:
                yaw = math.remainder(math.atan2(axis[1], axis[0]), math.pi)
                orientation = _yaw_orientation(yaw)
        result = self.motion.stabilize_surface(
            "left",
            marker,
            orientation=orientation,
            nearby_surface_z_m=rim_z,
            pressure_floor_n=4.3 if frame.lid_hinge_axis is not None else 3.2,
        )
        if result.success:
            self._support_point = marker
            self._stabilizer_contact = True
        return result

    def _release_stabilizer(self) -> MotionResult:
        if self._support_point is None:
            return MotionResult(False, "STABILIZER_NOT_APPLIED")
        self.motion.end_support()
        arm = self.runtime.arms["left"]
        orientation = arm.tcp_quat() if self.scene_id == "S-F3b" else DOWNWARD_QUAT
        return self.motion.move_line("left", _raised(arm.tcp_position(), 0.11), orientation)

    def _approach_lip(self) -> MotionResult:
        frame = self._refresh()
        reference = self._lid_reference
        origin, hinge_axis = frame.lid_hinge_m, frame.lid_hinge_axis
        if reference is not None:
            origin = origin or reference.origin
            hinge_axis = hinge_axis or reference.axis
        observed_angle = frame.lid_angle_deg
        if origin is None or hinge_axis is None or observed_angle is None:
            return MotionResult(False, "LID_FEATURE_NOT_VISIBLE")
        lip_point = frame.lid_lip_m
        if lip_point is None and reference is not None:
            lip_point = reference.lip_at(observed_angle, origin, hinge_axis)
        if lip_point is None:
            return MotionResult(False, "LID_FEATURE_NOT_VISIBLE")
        axis = unit(hinge_axis)
        yaw = math.atan2(float(axis[1]), float(axis[0])) - math.pi / 2.0
        radial = np.asarray(lip_point) - origin
        radial -= np.dot(radial, axis) * axis
        # The fingertips straddle the projecting lip beyond the lid plane.
        pitch = max(0.0, 12.0 - 0.20 * observed_angle) if self.runtime.dual else 0.0
        angle = math.radians(observed_angle + pitch)
        orientation = multiply_quaternions(
            axis_rotation(axis, angle), _yaw_orientation(math.remainder(yaw, math.pi))
        )
        forward = rotate_vector((1.0, 0.0, 0.0), orientation)
        lip = np.asarray(lip_point)
        if self.runtime.dual:
            lip_depth = 0.004 if observed_angle > 20.0 else -0.002
            target = vector(lip + 0.008 * unit(radial) + lip_depth * forward)
            result = self._grasp(
                target, orientation, approach=vector(-forward), pinch_preload_m=0.024
            )
        else:
            target = vector(lip + 0.009 * unit(radial) + 0.003 * forward)
            result = self._grasp(target, orientation, approach=vector(-forward))
        if result.success:
            self._lid_reference = _HingeReference(
                origin,
                hinge_axis,
                observed_angle,
                self.runtime.arms[self._arm].tcp_position(),
                lip_point,
            )
        return result

    def _clear_lid_view(self, *, open_gripper: bool = True) -> MotionResult:
        tool = self.runtime.arms[self._arm]
        if open_gripper:
            self.runtime.open_gripper(self._arm)
            _, block = self.motion.guarded_steps(
                round(0.18 / float(self.runtime.model.opt.timestep)), 18.0, 3.5
            )
            if block is not None:
                return MotionResult(False, block)
            self._holding = False
        orientation = tool.tcp_quat()
        raised = _raised(tool.tcp_position(), 0.055)
        moved = self.motion.move_line(self._arm, raised, orientation)
        if not moved.success:
            return moved
        aside = vector(np.asarray(tool.tcp_position()) + (0.0, 0.085, 0.018))
        return self.motion.move_line(self._arm, aside, orientation)

    def _hinge(self, requested: object) -> MotionResult:
        if (
            isinstance(requested, bool)
            or not isinstance(requested, (int, float))
            or not 0.0 <= requested <= 128.0
        ):
            return MotionResult(False, "INVALID_TARGET_ANGLE")
        retain_lid = requested > 0.0 and "HINGE_CLOSE_ARC" in {node.skill for node in self._nodes}
        tool = self.runtime.arms[self._arm]

        def observe_hinge() -> tuple[Vec3 | None, float | None]:
            measured = self._refresh()
            return measured.lid_hinge_m, measured.lid_angle_deg

        last_issue = MotionResult(False, "LID_ANGLE_NOT_VERIFIED")
        for attempt in range(3 if self._enable_compliance else 1):
            frame = self._refresh()
            if not tool.gripper_has_load():
                self._holding = False
                if not self._enable_compliance:
                    return MotionResult(False, "GRIP_LOST")
                if attempt == 0:
                    moved = self._clear_lid_view()
                    if not moved.success:
                        return moved
                regained = self._approach_lip()
                if not regained.success:
                    if regained.error_code != "EMPTY_GRIP":
                        return regained
                    last_issue = regained
                    moved = self._clear_lid_view()
                    if not moved.success:
                        return moved
                    continue
                frame = self._refresh()
            tcp = tool.tcp_position()
            if (
                frame.lid_hinge_m is not None
                and frame.lid_hinge_axis is not None
                and frame.lid_angle_deg is not None
                and frame.lid_lip_m is not None
            ):
                self._lid_reference = _HingeReference(
                    frame.lid_hinge_m,
                    frame.lid_hinge_axis,
                    frame.lid_angle_deg,
                    tcp,
                    frame.lid_lip_m,
                )
            reference = self._lid_reference
            if not self._holding or reference is None:
                return MotionResult(False, "LID_NOT_GRIPPED_OR_UNOBSERVABLE")
            axis = unit(reference.axis)
            radial = np.asarray(tcp) - reference.origin
            radial -= np.dot(radial, axis) * axis
            start = frame.lid_angle_deg
            if start is None:
                start = reference.angle_at(tcp)
            goal = float(requested)
            if requested > 0.0 and self._enable_compliance and (attempt > 0 or self.runtime.dual):
                goal = min(128.0, requested + 2.0 * (attempt + 1))
            result = self.motion.follow_arc(
                self._arm,
                reference.origin,
                reference.axis,
                float(np.linalg.norm(radial)),
                math.radians(start),
                math.radians(goal),
                compliant=self._enable_compliance,
                observe_hinge=(
                    observe_hinge
                    if self.runtime.dual and requested > 0.0 and self._enable_compliance
                    else None
                ),
            )
            if not result.success:
                if result.error_code not in {"GRIP_LOST", "POSE_TOLERANCE_EXCEEDED"}:
                    return result
                last_issue = result
                if not tool.gripper_has_load() and requested > 0.0:
                    moved = self._clear_lid_view()
                    if not moved.success:
                        return moved
                continue

            if requested == 0.0:
                measured = self._refresh().lid_angle_deg
                angle = reference.angle_at(tool.tcp_position()) if measured is None else measured
                if abs(angle) > 8.0:
                    continue
                self.runtime.data.ctrl[tool.actuator_ids] = tool.q
                for width in np.linspace(tool.gripper_width(), 0.08, 16):
                    tool.set_gripper(float(width))
                    _, block = self.motion.guarded_steps(6, 18.0, 3.5)
                    if block is not None:
                        return MotionResult(False, block)
                self._holding = False
                return MotionResult(True)

            if retain_lid:
                measured = self._refresh().lid_angle_deg
                angle = reference.angle_at(tool.tcp_position()) if measured is None else measured
                if abs(angle - requested) <= 6.0 and tool.gripper_has_load():
                    return MotionResult(True)
                continue

            moved = self._clear_lid_view()
            if not moved.success:
                return moved
            released_angle = self._refresh().lid_angle_deg
            if released_angle is not None and abs(released_angle - requested) <= 6.0:
                return MotionResult(True)
        return last_issue

    def _grasp_handle(self) -> MotionResult:
        frame = self._refresh()
        if frame.kettle_handle_m is None or frame.kettle_spout_m is None:
            return MotionResult(False, "KETTLE_FEATURE_NOT_VISIBLE")
        direction = np.asarray(frame.kettle_spout_m) - frame.kettle_handle_m
        # These are the fixed handle-to-spout offsets in the vessel's design.
        yaw = math.atan2(float(direction[1]), float(direction[0])) - math.atan2(-0.073, 0.125)
        handle = _raised(frame.kettle_handle_m, -0.022)
        result = self._grasp(handle, _yaw_orientation(math.remainder(yaw + math.pi / 2.0, math.pi)))
        if not result.success:
            return result
        tcp = self.runtime.arms[self._arm]
        px, orientation = tcp.tcp_position(), tcp.tcp_quat()
        w, x, y, z = orientation
        offset = np.asarray(frame.kettle_spout_m) - px
        self._spout_mark_local = vector(rotate_vector(offset, (w, -x, -y, -z)))
        self._spout_offset = self._spout_mark_local
        self._tilt_axis = (-math.sin(yaw), math.cos(yaw), 0.0)
        forward = np.cross(self._tilt_axis, UP)
        mouth = offset - (0.0, 0.0, 0.017)
        self._spout_mouth_in_vessel = (
            float(mouth @ forward),
            float(mouth @ self._tilt_axis),
            float(mouth[2]),
        )
        self._home_grasp = (px, orientation)
        return self.motion.move_line(self._arm, _raised(px, 0.14), orientation, require_grip=True)

    def _track_spout(self) -> tuple[Vec3 | None, Vec3 | None, Vec3 | None]:
        from bigsmall_harness.perception.everyday_contact import track_kettle_spout

        self._refresh()
        if self._spout_mark_local is None or self._observation is None:
            return None, None, None
        tool = self.runtime.arms[self._arm]
        position = np.asarray(tool.tcp_position())
        orientation = tool.tcp_quat()
        expected = vector(position + rotate_vector(self._spout_mark_local, orientation))
        mark, heading, normal = track_kettle_spout(self._observation, predicted_m=expected)
        if mark is not None:
            w, x, y, z = orientation
            inverse = (w, -x, -y, -z)
            self._spout_mark_local = vector(rotate_vector(np.asarray(mark) - position, inverse))
            offset = np.asarray(mark) - position - 0.017 * np.asarray(normal or UP)
            self._spout_offset = vector(rotate_vector(offset, inverse))
        if heading is not None and math.hypot(*heading[:2]) >= 0.45:
            horizontal = unit((-heading[1], heading[0], 0.0))
            if float(horizontal @ self._tilt_axis) < 0.0:
                horizontal = -horizontal
                heading = vector(-np.asarray(heading))
            self._tilt_axis = vector(horizontal)
        return mark, heading, normal

    def _track_alignment_spout(self) -> None:
        mark, _, roof_normal = self._track_spout()
        if mark is not None or roof_normal is None:
            return
        # Recover the last measured mouth-to-grasp vector in the observed vessel frame.
        # The purple roof remains visible at views that temporarily hide the yellow stripe.
        normal = unit(roof_normal)
        horizontal = np.cross(self._tilt_axis, UP)
        forward = unit(horizontal - float(horizontal @ normal) * normal)
        side = np.cross(normal, forward)
        along, across, high = self._spout_mouth_in_vessel
        mouth = along * forward + across * side + high * normal
        inverse = _inverse(self.runtime.arms[self._arm].tcp_quat())
        self._spout_offset = vector(rotate_vector(mouth, inverse))
        self._spout_mark_local = vector(rotate_vector(mouth + 0.017 * normal, inverse))

    def _pour_standoff(self) -> np.ndarray:
        if self.runtime.dual:
            # Stay within the cup while shortening the outstretched tilt arc toward the right base.
            return np.array([-0.010, 0.008, 0.086])
        return np.array([0.0, 0.0, 0.086])

    def _align_spout(self) -> MotionResult:
        frame = self._refresh()
        if not self._holding or frame.target_cup_mouth_m is None or self._spout_offset is None:
            return MotionResult(False, "TARGET_CUP_NOT_VISIBLE")
        tool = self.runtime.arms[self._arm]
        position, orientation = tool.tcp_position(), tool.tcp_quat()
        standoff = self._pour_standoff()
        target = vector(np.asarray(frame.target_cup_mouth_m) + standoff)
        self._track_alignment_spout()
        tcp = vector(np.asarray(target) - rotate_vector(self._spout_offset, orientation))
        height = max(0.270 if self.runtime.dual else 0.245, position[2], tcp[2])
        waypoints = [(position[0], position[1], height)]
        if self.runtime.dual:
            waypoints.append((tcp[0], max(tcp[1] + 0.045, 0.075), height))
        waypoints.append((tcp[0], tcp[1], height))
        for waypoint in waypoints:
            result = self.motion.move_line(self._arm, waypoint, orientation, require_grip=True)
            if not result.success:
                return result
        self._track_alignment_spout()
        refreshed = self._frame
        if refreshed is not None and refreshed.target_cup_mouth_m is not None:
            target = vector(np.asarray(refreshed.target_cup_mouth_m) + standoff)
        tcp = vector(np.asarray(target) - rotate_vector(self._spout_offset, orientation))
        result = self.motion.move_line(
            self._arm, (tcp[0], tcp[1], height), orientation, require_grip=True
        )
        if not result.success:
            return result
        result = self.motion.move_line(self._arm, tcp, orientation, require_grip=True)
        if result.success:
            self._cup_target = target
        return result

    def _pour(self) -> MotionResult:
        if self._cup_target is None or self._spout_offset is None or not self._holding:
            return MotionResult(False, "SPOUT_NOT_ALIGNED")
        standoff = self._pour_standoff()
        for attempt in range(2):
            target = self._cup_target
            aligned_rim = vector(np.asarray(target) - standoff)
            excessive_spill = False
            displaced_rim: Vec3 | None = None

            def stop_if_cup_moves(rim: Vec3 = aligned_rim) -> bool:
                nonlocal displaced_rim, excessive_spill
                frame = self._refresh()
                if (
                    frame.beads is not None
                    and frame.beads.confidence >= 0.35
                    and frame.beads.spill_ratio is not None
                    and frame.beads.spill_ratio > 0.15
                ):
                    excessive_spill = True
                    return True
                mouth = frame.target_cup_mouth_m
                if not self._stabilizer_contact:
                    return mouth is not None and math.dist(mouth[:2], rim[:2]) > 0.012
                if mouth is None or abs(mouth[2] - rim[2]) > 0.015:
                    return False
                if frame.target_cup_normal is not None and frame.target_cup_normal[2] < 0.90:
                    return False
                if math.dist(mouth[:2], rim[:2]) <= 0.012:
                    displaced_rim = None
                    return False
                # An occluded arc of the rim can briefly fit a different center.
                confirmed = (
                    displaced_rim is not None and math.dist(mouth[:2], displaced_rim[:2]) <= 0.009
                )
                displaced_rim = mouth
                return confirmed

            result = self.motion.pour_around_spout(
                self._arm,
                self._spout_offset,
                target,
                1.82 if self.runtime.dual else 1.93,
                tilt_axis=self._tilt_axis,
                stop_predicate=stop_if_cup_moves,
            )
            if excessive_spill:
                return MotionResult(False, "SPILL_LIMIT_EXCEEDED")
            if result.error_code != "POUR_VISUAL_INTERRUPT" or attempt:
                return result
            realigned = self._align_spout()
            if not realigned.success:
                return realigned
        return MotionResult(False, "POUR_VISUAL_INTERRUPT")

    def _kettle_foot_edge(
        self, mark: Vec3 | None, heading: Vec3 | None, normal: np.ndarray
    ) -> np.ndarray | None:
        if mark is None:
            if self._spout_mark_local is None:
                return None
            tool = self.runtime.arms[self._arm]
            mark = vector(
                np.asarray(tool.tcp_position())
                + rotate_vector(self._spout_mark_local, tool.tcp_quat())
            )
        if heading is None or abs(float(normal @ heading)) >= 0.30:
            heading = vector(np.cross(self._tilt_axis, UP))
        direction = unit(np.asarray(heading) - float(normal @ heading) * normal)
        side = unit(np.cross(normal, direction))
        center = np.asarray(mark) - 0.108 * direction - 0.11425 * normal
        return (
            center
            - math.copysign(0.046, direction[2]) * direction
            - math.copysign(0.041, side[2]) * side
        )

    def _level_on_support(self, supported: Callable[[], bool]) -> MotionResult:
        arm = self._arm
        tool = self.runtime.arms[arm]
        for _ in range(4):
            if tool.gripper_width() <= 0.008:
                return MotionResult(False, "GRIP_LOST")
            mark, heading, roof_normal = self._track_spout()
            if roof_normal is None:
                continue
            normal = unit(roof_normal)
            angle = math.acos(float(np.clip(normal[2], -1, 1)))
            if angle <= math.radians(12) and supported():
                return MotionResult(True)
            position, orientation = tool.tcp_position(), tool.tcp_quat()
            if angle > math.radians(12):
                edge = self._kettle_foot_edge(mark, heading, normal)
                if edge is None or angle > math.radians(45):
                    return MotionResult(False, "VESSEL_NOT_LEVEL_FOR_RELEASE")
                offset = rotate_vector(edge - position, _inverse(orientation))
                correction = axis_rotation(np.cross(normal, UP), min(angle, math.radians(8)))
                orientation = multiply_quaternions(correction, orientation)
                position = vector(edge - rotate_vector(offset, orientation) + (0.0, 0.0, 0.0015))
                corrected = self.motion.move_pose(
                    arm, position, orientation, steps=72, ik_position_tolerance_m=0.002
                )
                if not corrected.success:
                    return corrected
            if not supported():
                actual = tool.tcp_position()
                moved = self.motion.move_pose(
                    arm,
                    _raised(actual, -0.003),
                    orientation,
                    steps=64,
                    allow_contact=True,
                    contact_reached=supported,
                    ik_position_tolerance_m=0.002,
                )
                if not moved.success:
                    return moved
        _, _, roof_normal = self._track_spout()
        if roof_normal is not None and roof_normal[2] >= math.cos(math.radians(12)) and supported():
            return MotionResult(True)
        return MotionResult(False, "VESSEL_NOT_LEVEL_FOR_RELEASE")

    def _return_vessel(self) -> MotionResult:
        if self._home_grasp is None or not self._holding:
            return MotionResult(False, "KETTLE_NOT_GRIPPED")
        arm = self._arm
        tool = self.runtime.arms[arm]
        current, orientation = tool.tcp_position(), tool.tcp_quat()
        home, _ = self._home_grasp
        clearance = max(0.305 if self.runtime.dual else 0.265, current[2])
        place_y = home[1] - 0.060
        waypoints = [(current[0], current[1], clearance)]
        if self.runtime.dual:
            # Retract toward the right arm base before traversing the shared cup lane.
            transit_x = min(0.390, current[0], home[0])
            waypoints.extend([(transit_x, current[1], clearance), (transit_x, place_y, clearance)])
        waypoints.append((home[0], place_y, clearance))
        for waypoint in waypoints:
            moved = self.motion.move_line(arm, waypoint, orientation, require_grip=True)
            if not moved.success:
                return moved

        air_target = math.radians(10 if self.runtime.dual else 7)
        for correction_count in range(9):
            if tool.gripper_width() <= 0.008:
                return MotionResult(False, "GRIP_LOST")
            mark, heading, roof_normal = self._track_spout()
            pivot = tool.tcp_position()
            orientation = tool.tcp_quat()
            turn_axis: Vec3 | np.ndarray
            if roof_normal is None:
                # The suspended vessel rolls toward the side away from its handle. A small
                # correction about the observed pour axis's perpendicular exposes the roof.
                turn_axis = np.cross(UP, self._tilt_axis)
                turn = math.radians(16)
            else:
                normal = unit(roof_normal)
                angle = math.acos(float(np.clip(normal[2], -1, 1)))
                max_angle = math.radians(12) if correction_count == 8 else air_target
                if angle <= max_angle:
                    edge = self._kettle_foot_edge(mark, heading, normal)
                    if edge is not None:
                        break
                    turn_axis, turn = UP, math.radians(10)
                else:
                    turn_axis, turn = np.cross(normal, UP), min(angle, math.radians(28))
            if correction_count == 8:
                return MotionResult(False, "VESSEL_NOT_LEVEL_FOR_RELEASE")
            for fraction in (0.25, 0.50, 0.75, 1.0):
                goal = multiply_quaternions(axis_rotation(turn_axis, turn * fraction), orientation)
                moved = self.motion.move_pose(arm, pivot, goal, steps=44)
                if not moved.success:
                    return moved
        else:
            return MotionResult(False, "VESSEL_NOT_LEVEL_FOR_RELEASE")

        current, orientation = tool.tcp_position(), tool.tcp_quat()
        lowest = float(edge[2])
        contact_z = current[2] - lowest
        carrying_force_z = float(self.motion.force_world(arm)[2])

        def supported() -> bool:
            return float(self.motion.force_world(arm)[2]) - carrying_force_z >= 1.45

        # A hanging vessel can roll again as the wrist changes joints on the descent.
        # Probe for support before the predicted foot reaches the plane.
        hover_z = min(current[2], contact_z + 0.078)
        approach = (current[0], current[1], hover_z)
        moved = self.motion.move_line(arm, approach, orientation, require_grip=True)
        if not moved.success:
            return moved
        for height in np.linspace(hover_z, contact_z - 0.006, 22)[1:]:
            if tool.gripper_width() <= 0.008:
                return MotionResult(False, "GRIP_LOST")
            target = (current[0], current[1], float(height))
            moved = self.motion.move_pose(
                arm,
                target,
                orientation,
                steps=64,
                allow_contact=True,
                contact_reached=supported,
                ik_position_tolerance_m=0.0035,
            )
            if not moved.success:
                return moved
            if supported():
                _, block = self.motion.guarded_steps(32, 18.0, 3.5)
                if block is not None:
                    return MotionResult(False, block)
                if supported():
                    break
        else:
            return MotionResult(False, "VESSEL_NOT_SUPPORTED")

        seated = self._level_on_support(supported)
        if not seated.success:
            return seated
        current, orientation = tool.tcp_position(), tool.tcp_quat()
        for opening in np.linspace(tool.gripper_width(), 0.08, 12)[1:]:
            tool.set_gripper(float(opening))
            _, block = self.motion.guarded_steps(12, 18.0, 3.5)
            if block is not None:
                return MotionResult(False, block)
        self._holding = False
        return self.motion.move_line(arm, (current[0], current[1], clearance), orientation)

    def _pick_plug(self) -> MotionResult:
        live = self._refresh()
        reference = self._plug_reference
        frame = live
        reused_or_obscured_roof = False
        if (
            self.runtime.dual
            and reference is not None
            and reference.plug_center_m is not None
            and live.plug_center_m is not None
            and math.dist(live.plug_center_m, reference.plug_center_m) <= 0.014
            and live.plug_center_m[2] < reference.plug_center_m[2] - 0.003
        ):
            # Keep the earlier approach clearance when the nearby roof appears lower
            # after the support arm has settled and the flexible cable has shifted.
            frame = reference
            reused_or_obscured_roof = True
        if (
            live.plug_center_m is None or live.plug_top_normal is None or live.plug_axis is None
        ) and reference is not None:
            frame = reference
            anchor = frame.plug_center_m
            if anchor is not None:
                lookout = (anchor[0] - 0.042, anchor[1] + 0.024, anchor[2] + 0.150)
                looked = self.motion.move_pose(self._arm, lookout, DOWNWARD_QUAT)
                if not looked.success:
                    return looked
                reused_or_obscured_roof = True
                viewed = self._refresh()
                if (
                    viewed.plug_center_m is not None
                    and viewed.plug_top_normal is not None
                    and viewed.plug_axis is not None
                    and math.dist(viewed.plug_center_m, anchor) < 0.014
                ):
                    frame = viewed
        if frame.plug_center_m is None or frame.plug_top_normal is None or frame.plug_axis is None:
            return MotionResult(False, "PLUG_NOT_VISIBLE")

        normal = unit(frame.plug_top_normal)
        axis = frame.plug_axis
        anchor_axis = None if self._plug_reference is None else self._plug_reference.plug_axis
        if anchor_axis is not None and abs(float(unit(axis) @ unit(anchor_axis))) < 0.86:
            axis = anchor_axis
        grasp_position = np.asarray(frame.plug_center_m) - 0.010 * normal
        # An appreciably nonlevel prong row makes an along-face correction unreliable.
        use_face_approach = not self.runtime.dual and abs(float(unit(axis)[2])) <= 0.20
        if self.runtime.dual:
            # The tabletop supports both prongs at the same height. Its intersection
            # with the measured tilted roof gives a stable heading for the pin row.
            level_row = np.cross(UP, normal)
            if float(np.linalg.norm(level_row)) > 0.33:
                level_row = unit(level_row)
                agreement = float(level_row @ unit(axis))
                if abs(agreement) > 0.90:
                    axis = vector(math.copysign(1.0, agreement) * level_row)
            # Seat the pads on the flat grip face beside the retaining shoulder.
            # An earlier roof or a partially obscured view can place the pads
            # too high. A deeper pinch seats them below the retaining shoulder.
            grip_depth = 0.0025 if reused_or_obscured_roof else 0.001
            grasp_position += 0.004 * unit(axis) - grip_depth * normal
        elif use_face_approach:
            # Line up on the flat face inside the grip shoulders before closing.
            grasp_position += 0.004 * unit(axis) - 0.0015 * normal
        orientation = orientation_from_axes(-normal, np.cross(normal, axis))
        approach = UP
        if self.runtime.dual:
            approach = vector(normal)
        elif use_face_approach:
            approach = vector(unit(0.60 * np.asarray(UP) + 0.40 * normal))
        result = self._grasp(vector(grasp_position), orientation, approach=approach)
        if not result.success:
            return result

        tool = self.runtime.arms[self._arm]
        pickup = self._plug_pose_in_tool(frame, tool.tcp_position(), tool.tcp_quat(), axis=axis)
        lift = vector(np.asarray(tool.tcp_position()) + [0.0, 0.0, 0.13])
        result = self.motion.move_line(self._arm, lift, orientation, require_grip=True)
        if not result.success:
            return result

        # Refresh the transform while the held plug is above its support surface.
        # A reliable pickup observation still supplies the offset if the jaws hide its face.
        lifted = self._refresh()
        measured = self._plug_pose_in_tool(lifted, tool.tcp_position(), tool.tcp_quat())
        self._plug_in_tool = pickup
        if (
            pickup is not None
            and measured is not None
            and math.dist(pickup[0], measured[0]) < 0.028
        ):
            # The camera can still fit the roof plane when a finger covers one
            # side of the box. Use that axial depth even if the heading is ambiguous.
            pickup_axis = rotate_vector((0.0, 0.0, 1.0), pickup[1])
            pickup_normal = rotate_vector((1.0, 0.0, 0.0), pickup[1])
            measured_axis = rotate_vector((0.0, 0.0, 1.0), measured[1])
            measured_normal = rotate_vector((1.0, 0.0, 0.0), measured[1])
            delta = np.asarray(measured[0]) - pickup[0]
            if float(pickup_normal @ measured_normal) >= 0.94:
                tip = np.asarray(pickup[0]) + float(delta @ measured_normal) * measured_normal
                if abs(float(pickup_axis @ measured_axis)) >= 0.87:
                    tip = np.asarray(measured[0])
                    pickup_axis = measured_axis
                quat = orientation_from_axes(
                    measured_normal, np.cross(pickup_axis, measured_normal)
                )
                self._plug_in_tool = vector(tip), quat
        return result

    @staticmethod
    def _plug_pose_in_tool(
        frame: EverydayPerception, tcp: Vec3, quat: Quat, *, axis: Vec3 | None = None
    ) -> tuple[Vec3, Quat] | None:
        if frame.plug_center_m is None or frame.plug_top_normal is None or frame.plug_axis is None:
            return None
        normal = unit(frame.plug_top_normal)
        heading = unit(axis or frame.plug_axis)
        orientation = orientation_from_axes(-normal, np.cross(normal, heading))
        # The plug frame origin is halfway between the two pin tips. The visible face
        # is one 36 mm body and one 18 mm pin length back from this origin.
        tip_center = np.asarray(frame.plug_center_m) - 0.054 * normal
        inverse_tool = _inverse(quat)
        return (
            vector(rotate_vector(tip_center - tcp, inverse_tool)),
            multiply_quaternions(inverse_tool, orientation),
        )

    @staticmethod
    def _socket_match(frame: EverydayPerception, selected: object, reference: Vec3) -> Vec3 | None:
        nearby = [
            socket
            for socket in frame.socket_slots
            if math.dist(socket.center_m, reference) <= 0.008
        ]
        if any(socket.occupancy == "occupied" for socket in nearby):
            return None
        if frame.free_socket_m is not None:
            distance = math.dist(frame.free_socket_m, reference)
            if distance <= 0.008:
                return frame.free_socket_m
            if frame.free_socket_id not in (None, selected) and distance >= 0.040:
                return None
        free = [socket.center_m for socket in nearby if socket.occupancy == "free"]
        return free[0] if len(free) == 1 else reference

    def _align_socket(self, selected: object) -> MotionResult:
        live = self._refresh()
        frame = self._socket_reference or live
        if (
            not self._holding
            or self._plug_in_tool is None
            or frame is None
            or frame.free_socket_m is None
            or frame.free_socket_axis is None
        ):
            return MotionResult(False, "FREE_SOCKET_NOT_VISIBLE")
        if selected not in ("slot_a", "slot_b") or selected != frame.free_socket_id:
            return MotionResult(False, "SOCKET_OCCUPIED_OR_AMBIGUOUS")

        original = self._socket_match(live, selected, frame.free_socket_m)
        if original is None:
            return MotionResult(False, "SOCKET_OCCUPIED_OR_AMBIGUOUS")
        axis = frame.free_socket_axis
        yaw = math.atan2(axis[1], axis[0])
        tool_tip, plug_quat = self._plug_in_tool
        tool = self.runtime.arms[self._arm]
        current = tool.tcp_quat()
        orientations = sorted(
            (
                multiply_quaternions(_yaw_orientation(heading), _inverse(plug_quat))
                for heading in (yaw, yaw + math.pi)
            ),
            key=lambda candidate: -abs(float(np.dot(current, candidate))),
        )
        side = 0.060 * np.cross(UP, axis)
        if side[0] > 0.0:
            side *= -1.0
        look_offset = (0.0, 0.025, 0.025) if self.runtime.dual else (0.0, 0.0, 0.0)
        hover = vector(np.asarray(_raised(original, 0.15)) + side + look_offset)
        high = _raised(tool.tcp_position(), 0.065)
        raised = self.motion.move_line(self._arm, high, current, require_grip=True)
        if not raised.success:
            return raised
        orientation = orientations[0]
        start = np.asarray(tool.tcp_quat())
        end = np.asarray(orientation) * (-1.0 if float(start @ orientation) < 0.0 else 1.0)
        turn_steps = 120 if self.runtime.dual else 52
        for fraction in (0.25, 0.5, 0.75, 1.0):
            q = unit(start + fraction * (end - start))
            intermediate = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            turned = self.motion.move_pose(self._arm, high, intermediate, steps=turn_steps)
            if not turned.success:
                return turned
        above_look = (hover[0], hover[1], high[2])
        staged = self.motion.move_line(self._arm, above_look, orientation, require_grip=True)
        if not staged.success:
            return staged
        reached = self.motion.move_line(self._arm, hover, orientation, require_grip=True)
        if not reached.success:
            return reached
        if tool.gripper_width() < 0.010:
            return MotionResult(False, "GRIP_LOST")

        precise = self._socket_match(self._refresh(), selected, frame.free_socket_m)
        if precise is None:
            return MotionResult(False, "SOCKET_OCCUPIED_OR_AMBIGUOUS")
        if self.runtime.dual:
            for orientation in orientations:
                entry = vector(np.asarray(precise) - rotate_vector(tool_tip, orientation))
                approach = self.motion.move_socket_column(self._arm, entry, orientation)
                if approach.success or approach.error_code != "UNREACHABLE":
                    break
        else:
            entry = vector(np.asarray(precise) - rotate_vector(tool_tip, orientation))
            over_slot = self.motion.move_line(
                self._arm, _raised(entry, 0.058), orientation, require_grip=True
            )
            if not over_slot.success:
                return over_slot
            approach = self.motion.move_pose(
                self._arm,
                _raised(entry, 0.016),
                orientation,
                steps=92,
                position_tolerance_m=0.0026,
                ik_position_tolerance_m=0.00035,
            )
            if approach.error_code == "UNREACHABLE" and approach.physics_steps == 0:
                approach = self.motion.move_line(
                    self._arm, _raised(entry, 0.016), orientation, require_grip=True
                )
        if tool.gripper_width() < 0.010:
            return MotionResult(False, "GRIP_LOST")
        if approach.success:
            self._slot_center, self._slot_entry = precise, entry
            self._slot_orientation = orientation
            self._slot_look = hover
        return approach

    def _plug_depth_from_tool(self) -> float:
        if self._slot_center is None or self._plug_in_tool is None:
            return -math.inf
        tool_tip, plug_quat = self._plug_in_tool
        tool = self.runtime.arms[self._arm]
        quat = tool.tcp_quat()
        tip = np.asarray(tool.tcp_position()) + rotate_vector(tool_tip, quat)
        heading = rotate_vector((0.0, 0.0, 1.0), multiply_quaternions(quat, plug_quat))
        higher_pin_z = float(tip[2]) + 0.0095 * abs(float(heading[2]))
        return self._slot_center[2] - higher_pin_z

    @staticmethod
    def _seated_plug_visible(frame: EverydayPerception, reference: Vec3) -> bool:
        top = frame.plug_center_m
        normal = frame.plug_top_normal
        if top is None or normal is None or normal[2] < 0.94:
            return False
        # Reobserve the local collar so that modest motion of the strip during
        # insertion does not shift the deck out of the post-release check.
        nearby = [
            socket
            for socket in frame.socket_slots
            if math.dist(socket.center_m, reference) <= 0.030
        ]
        if any(socket.occupancy == "free" for socket in nearby):
            return False
        deck = [reference, *(socket.center_m for socket in nearby)]
        return any(
            0.028 <= top[2] - center[2] <= 0.046 and math.dist(top[:2], center[:2]) <= 0.013
            for center in deck
        )

    def _released_plug_visible(self) -> bool:
        frame = self._refresh()
        return self._slot_center is not None and self._seated_plug_visible(frame, self._slot_center)

    def _socket_has_moved(self) -> bool:
        before = self._socket_reference
        now = self._refresh()
        if before is None or self._slot_center is None or now.free_socket_m is None:
            return False
        free_shift = np.asarray(now.free_socket_m) - self._slot_center
        if math.hypot(*free_shift) <= 0.018:
            return False
        for previous, current in (
            (before.occupied_socket_m, now.occupied_socket_m),
            (before.stabilize_m, now.stabilize_m),
        ):
            if previous is None or current is None:
                continue
            shift = np.asarray(current) - previous
            if math.hypot(*shift) > 0.014 and math.dist(shift, free_shift) < 0.045:
                return True
        return now.free_socket_id == before.free_socket_id and math.hypot(*free_shift) > 0.035

    def _insert(self) -> MotionResult:
        if self._slot_entry is None or self._slot_orientation is None or not self._holding:
            return MotionResult(False, "SOCKET_NOT_ALIGNED")
        if self.runtime.dual and self._socket_has_moved():
            return MotionResult(False, "SOCKET_MOVED_DURING_ALIGNMENT")
        tool = self.runtime.arms[self._arm]
        if tool.gripper_width() < 0.010:
            return MotionResult(False, "GRIP_LOST")
        orientation = self._slot_orientation
        result = self.motion.compliant_insert(
            self._arm,
            self._slot_entry,
            DOWN,
            orientation,
            0.0145,
            compliant=self._enable_compliance,
            depth_feedback=self._plug_depth_from_tool,
        )
        if not result.success:
            return result
        for opening in np.linspace(tool.gripper_width(), 0.08, 12)[1:]:
            tool.set_gripper(float(opening))
            _, block = self.motion.guarded_steps(12, 18.0, 3.5)
            if block is not None:
                return MotionResult(False, block)
        self._holding = False
        retreat = self.motion.move_line(self._arm, _raised(tool.tcp_position(), 0.070), orientation)
        if not retreat.success:
            return retreat
        _, block = self.motion.guarded_steps(220, 18.0, 3.5)
        if block is not None:
            return MotionResult(False, block)
        if self._released_plug_visible():
            return retreat
        if self._slot_look is not None:
            lookout = self.motion.move_pose(self._arm, self._slot_look, orientation)
            if not lookout.success:
                return lookout
        verified = self._released_plug_visible()
        return MotionResult(verified, None if verified else "RELEASED_PLUG_NOT_VERIFIED")

    def inject_fault(self, fault_type: str, *, during_pour: bool = False) -> None:
        self._judge.inject_fault(fault_type, during_pour=during_pour)

    def evaluate(self) -> OfflineEvaluation:
        return self._judge.evaluate(
            completed=self.completed,
            stabilizer_contact=self._stabilizer_contact,
            compliance_iterations=self.motion.compliance_iterations,
        )
