"""Pose-controlled contact primitives using robot encoders and wrist F/T."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from bigsmall_harness.core.safety import SafetyLimits
from bigsmall_harness.envs.generalized_mujoco.kinematics import DOWNWARD_QUAT, MotionResult

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


def vector(value: np.ndarray) -> Vec3:
    return float(value[0]), float(value[1]), float(value[2])


def unit(value: Vec3 | np.ndarray) -> np.ndarray:
    direction = np.asarray(value, dtype=float)
    length = float(np.linalg.norm(direction))
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError("axis must be a nonzero finite vector")
    return direction / length


def axis_rotation(axis: Vec3 | np.ndarray, angle_rad: float) -> Quat:
    x, y, z = vector(unit(axis) * math.sin(angle_rad / 2.0))
    return math.cos(angle_rad / 2.0), x, y, z


def multiply_quaternions(a: Quat, b: Quat) -> Quat:
    result = np.empty(4, dtype=float)
    mujoco.mju_mulQuat(result, np.asarray(a), np.asarray(b))
    return float(result[0]), float(result[1]), float(result[2]), float(result[3])


def rotate_vector(value: Vec3 | np.ndarray, quat: Quat) -> np.ndarray:
    rotation = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(rotation, np.asarray(quat))
    return np.asarray(rotation.reshape(3, 3) @ value, dtype=float)


def orientation_from_axes(x_axis: Vec3 | np.ndarray, y_axis: Vec3 | np.ndarray) -> Quat:
    x = unit(x_axis)
    z = unit(np.cross(x, y_axis))
    y = np.cross(z, x)
    result = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(result, np.column_stack((x, y, z)).reshape(9))
    return float(result[0]), float(result[1]), float(result[2]), float(result[3])


def pose_about_spout(
    spout_world: Vec3,
    spout_offset_local: Vec3,
    upright: Quat,
    tilt_axis: Vec3,
    tilt_rad: float,
) -> tuple[Vec3, Quat]:
    orientation = multiply_quaternions(axis_rotation(tilt_axis, tilt_rad), upright)
    return vector(np.asarray(spout_world) - rotate_vector(spout_offset_local, orientation)), (
        orientation
    )


def signed_hinge_travel(axis: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    start_radial = start - np.dot(start, axis) * axis
    end_radial = end - np.dot(end, axis) * axis
    return math.atan2(
        float(np.dot(np.cross(start_radial, end_radial), axis)),
        float(np.dot(start_radial, end_radial)),
    )


@dataclass
class _SupportHold:
    arm: str
    point: Vec3
    orientation: Quat
    contact_height_m: float
    last_update_step: int
    pressure_floor_n: float


class ContactMotion:
    """Bounded pose servo for the new simulation scenes."""

    def __init__(
        self,
        runtime: SceneRuntime,
        *,
        enable_ft_shield: bool = True,
        limits: SafetyLimits | None = None,
    ) -> None:
        self.runtime = runtime
        self.enable_ft_shield = enable_ft_shield
        self.limits = limits or SafetyLimits()
        self.compliance_iterations = 0
        self._support: _SupportHold | None = None

    def force_world(self, arm: str) -> np.ndarray:
        force = self.runtime.wrist_wrench(arm)[:3]
        return rotate_vector(force, self.runtime.arms[arm].tcp_quat())

    def _block_reason(self, force_limit: float, torque_limit: float) -> str | None:
        if self.runtime.dual and (
            self.runtime.arm_collision_events or self.runtime.latest_arm_capsule_distance() < 0.020
        ):
            return "BIMANUAL_CAPSULE_SEPARATION_VIOLATION"
        if self.enable_ft_shield:
            for arm in self.runtime.arms:
                force, torque = self.runtime.wrist_norms(arm)
                if not math.isfinite(force) or force > force_limit:
                    return "FORCE_LIMIT_EXCEEDED"
                if not math.isfinite(torque) or torque > torque_limit:
                    return "TORQUE_LIMIT_EXCEEDED"
        return None

    def guarded_steps(
        self,
        steps: int,
        force_limit: float,
        torque_limit: float,
    ) -> tuple[int, str | None]:
        reason: str | None = None

        def stop() -> bool:
            nonlocal reason
            reason = self._block_reason(force_limit, torque_limit)
            return reason is not None

        count = self.runtime.step_physics(steps, stop_when=stop)
        if reason is not None:
            self.end_support()
            if reason in {"FORCE_LIMIT_EXCEEDED", "TORQUE_LIMIT_EXCEEDED"}:
                self.runtime.record_ft_block()
            for arm in self.runtime.arms.values():
                self.runtime.data.ctrl[arm.actuator_ids] = arm.q
        return count, reason

    def move_pose(
        self,
        arm: str,
        position: Vec3,
        quat: Quat,
        *,
        steps: int = 64,
        max_force_n: float | None = None,
        max_torque_nm: float | None = None,
        position_tolerance_m: float = 0.005,
        allow_contact: bool = False,
        contact_reached: Callable[[], bool] | None = None,
        ik_position_tolerance_m: float | None = None,
        keep_servo_continuity: bool = False,
    ) -> MotionResult:
        x, y, z = position
        ws = self.limits.workspace
        if not (
            ws.x_min <= x <= ws.x_max and ws.y_min <= y <= ws.y_max and ws.z_min <= z <= ws.z_max
        ):
            return MotionResult(False, "WORKSPACE_BOUND_EXCEEDED")
        if not all(math.isfinite(value) for value in quat) or math.hypot(*quat) < 1e-8:
            return MotionResult(False, "INVALID_ORIENTATION")
        arm_kinematics = self.runtime.arms[arm]
        start = arm_kinematics.q.copy()
        clearance = self.runtime.latest_arm_capsule_distance()

        def safe_path(candidate: np.ndarray) -> bool:
            if not self.runtime.dual:
                return True
            if clearance > 0.090 and float(np.max(np.abs(candidate - start))) < 0.12:
                return True
            return self.runtime.arm_path_has_clearance(arm, start, candidate, 0.034)

        goal = None
        for initial in (start, np.zeros(7)):
            candidate = arm_kinematics.solve_ik(
                position,
                quat,
                start_q=initial,
                position_tolerance_m=ik_position_tolerance_m or min(0.0015, position_tolerance_m),
                allow_approximate=False,
            )
            if candidate is not None and safe_path(candidate):
                goal = candidate
                break
        if goal is None:
            rng = np.random.default_rng(42)
            candidates: list[np.ndarray] = []
            for initial in rng.uniform(arm_kinematics.lower, arm_kinematics.upper, (12, 7)):
                candidate = arm_kinematics.solve_ik(
                    position,
                    quat,
                    start_q=initial,
                    max_iters=160,
                    position_tolerance_m=(
                        ik_position_tolerance_m or min(0.0025, position_tolerance_m)
                    ),
                    allow_approximate=False,
                )
                if candidate is not None and safe_path(candidate):
                    candidates.append(candidate)
            if not candidates:
                return MotionResult(False, "UNREACHABLE")
            goal = min(candidates, key=lambda q: float(np.max(np.abs(q - start))))
        dt = float(self.runtime.model.opt.timestep)
        distance = float(np.max(np.abs(goal - start)))
        # Maximum velocity of the smoothstep profile is 1.5 times its mean.
        samples = max(1, steps, math.ceil(1.5 * distance / (1.3 * dt)))
        force_limit = min(self.limits.max_wrist_force_n, max_force_n or math.inf)
        torque_limit = min(self.limits.max_wrist_torque_nm, max_torque_nm or math.inf)
        actuators = arm_kinematics.actuator_ids
        initial_command = start
        if keep_servo_continuity:
            previous = self.runtime.data.ctrl[actuators]
            if float(np.max(np.abs(previous - start))) < 0.075:
                initial_command = previous
                samples = max(
                    samples,
                    math.ceil(1.5 * float(np.max(np.abs(goal - previous))) / (1.3 * dt)),
                )
        moved = 0
        for index in range(1, samples + 1):
            t = index / samples
            blend = t * t * (3.0 - 2.0 * t)
            self.runtime.data.ctrl[actuators] = initial_command + blend * (goal - initial_command)
            count, reason = self.guarded_steps(1, force_limit, torque_limit)
            moved += count
            if reason is not None:
                return MotionResult(False, reason, physics_steps=moved)
            if contact_reached is not None and contact_reached():
                return MotionResult(True, physics_steps=moved)
        target = np.asarray(position)
        error = float(np.linalg.norm(target - arm_kinematics.tcp_position()))
        if error > position_tolerance_m and not allow_contact:
            count, reason = self.guarded_steps(max(1, round(0.16 / dt)), force_limit, torque_limit)
            moved += count
            if reason is not None:
                return MotionResult(False, reason, physics_steps=moved)
            error = float(np.linalg.norm(target - arm_kinematics.tcp_position()))
        orientation_dot = abs(float(np.dot(unit(np.asarray(quat)), arm_kinematics.tcp_quat())))
        orientation_error = math.degrees(2.0 * math.acos(min(1.0, orientation_dot)))
        reached = allow_contact or (error <= position_tolerance_m and orientation_error <= 8.0)
        return MotionResult(
            reached, None if reached else "POSE_TOLERANCE_EXCEEDED", error, orientation_error, moved
        )

    def move_line(
        self, arm: str, position: Vec3, quat: Quat, *, require_grip: bool = False
    ) -> MotionResult:
        kinematics = self.runtime.arms[arm]
        start = np.asarray(kinematics.tcp_position())
        delta = np.asarray(position) - start
        count = max(1, math.ceil(float(np.linalg.norm(delta)) / 0.04))
        result = MotionResult(True)
        for index in range(1, count + 1):
            if require_grip and kinematics.gripper_width() < 0.008:
                return MotionResult(False, "GRIP_LOST")
            waypoint = vector(start + (index / count) * delta)
            result = self.move_pose(arm, waypoint, quat, steps=32, position_tolerance_m=0.006)
            if not result.success:
                break
        if require_grip and kinematics.gripper_width() < 0.008:
            return MotionResult(False, "GRIP_LOST")
        return result

    def follow_arc(
        self,
        arm: str,
        hinge_origin: Vec3,
        hinge_axis: Vec3,
        radius_m: float,
        start_rad: float,
        target_rad: float,
        *,
        compliant: bool = True,
        max_torque_nm: float = 3.5,
        observe_hinge: Callable[[], tuple[Vec3 | None, float | None]] | None = None,
    ) -> MotionResult:
        kinematics = self.runtime.arms[arm]
        axis = unit(hinge_axis)
        origin = np.asarray(hinge_origin)
        start = np.asarray(kinematics.tcp_position()) - origin
        axial = axis * float(np.dot(start, axis))
        measured_radial = start - axial
        if float(np.linalg.norm(measured_radial)) < 0.005 or radius_m <= 0.0:
            return MotionResult(False, "INVALID_HINGE_ARC")
        radial = radius_m * unit(measured_radial)
        tracked_origin = origin.copy()
        initial_orientation = kinematics.tcp_quat()
        closing = compliant and 0.0 <= target_rad <= 0.05 and start_rad > target_rad
        watch_grasp = self.runtime.dual and compliant and target_rad > start_rad
        initial_gap = kinematics.gripper_width()

        def grip_slipping() -> bool:
            return watch_grasp and kinematics.gripper_width() < initial_gap - 0.003

        def gentle_stop() -> bool:
            load, _ = self.runtime.wrist_norms(arm)
            if load < 8.0:
                return False
            current = np.asarray(kinematics.tcp_position()) - origin
            measured = start_rad + signed_hinge_travel(axis, start, current)
            return measured <= math.radians(4.0)

        count = max(1, math.ceil(abs(target_rad - start_rad) / 0.027))
        main_arc = np.linspace(start_rad, target_rad, count + 1)[1:]
        if closing:
            slow_from = min(start_rad, math.radians(8.0))
            main_arc = main_arc[main_arc > slow_from]
            slow_count = max(1, math.ceil((slow_from - target_rad) / 0.005))
            slow_arc = np.linspace(slow_from, target_rad, slow_count + 1)
            main_arc = np.concatenate((main_arc, slow_arc))
        result = MotionResult(True)
        compensation = np.zeros(3)
        grip_depth_relief = 0.0
        visual_depth = 0.0
        for index, angle in enumerate(main_arc, start=1):
            if not kinematics.gripper_has_load():
                return MotionResult(False, "GRIP_LOST")
            if closing and gentle_stop():
                return result
            near_stop = closing and angle <= math.radians(8.0)
            rotation = axis_rotation(axis, float(angle) - start_rad)
            offset = rotate_vector(radial, rotation)
            tangent = unit(np.cross(axis, offset))
            orientation = multiply_quaternions(rotation, initial_orientation)
            forward = rotate_vector((1.0, 0.0, 0.0), orientation)
            if compliant:
                force = self.force_world(arm)
                projected = np.dot(force, axis) * axis + np.dot(force, tangent) * tangent
                compensation = np.clip(0.65 * compensation + 0.00022 * projected, -0.003, 0.003)
                # Axial reaction from the lip calls for a small deeper purchase.
                load = float(np.dot(force, forward))
                gain = 0.0007 if self.runtime.dual else 0.0005
                grip_depth_relief = float(np.clip(0.88 * grip_depth_relief + gain * load, 0, 0.010))
                self.compliance_iterations += 1
            duration = 72 if near_stop else 64 if self.runtime.dual and compliant else 44
            depth = grip_depth_relief
            if compliant and target_rad > start_rad:
                # Keep the fingers engaged as the load shifts across the hinge.
                if self.runtime.dual:
                    depth += 0.019 * max(0.0, math.sin(float(angle)) - math.sin(start_rad))
                    depth += visual_depth
                else:
                    mid_arc = max(start_rad, math.radians(55.0))
                    blend = float(np.clip((angle - mid_arc) / math.radians(28.0), 0.0, 1.0))
                    depth += 0.009 * blend
            result = self.move_pose(
                arm,
                vector(tracked_origin + axial + offset + compensation + depth * forward),
                orientation,
                steps=duration,
                max_torque_nm=max_torque_nm,
                position_tolerance_m=0.009,
                ik_position_tolerance_m=0.00015 if near_stop else None,
                contact_reached=(
                    gentle_stop if closing else grip_slipping if watch_grasp else None
                ),
                keep_servo_continuity=self.runtime.dual and compliant,
            )
            if not result.success or (closing and gentle_stop()):
                return result
            if grip_slipping():
                self.runtime.data.ctrl[kinematics.actuator_ids] = kinematics.q
                kinematics.set_gripper(0.08)
                return MotionResult(False, "GRIP_LOST", physics_steps=result.physics_steps)
            if observe_hinge is not None and (index % 4 == 0 or index == len(main_arc)):
                observed_origin, observed_angle = observe_hinge()
                if observed_origin is not None and math.dist(observed_origin, hinge_origin) < 0.04:
                    shift = np.asarray(observed_origin) - tracked_origin
                    tracked_origin += np.clip(0.65 * shift, -0.004, 0.004)
                if observed_angle is not None and target_rad > start_rad:
                    lag = math.degrees(angle) - observed_angle
                    if abs(lag) <= 24.0:
                        extra = float(np.clip(0.002 * (lag - 2.0), 0.0, 0.016))
                        visual_depth += float(np.clip(extra - visual_depth, -0.003, 0.003))
                    if angle > target_rad - math.radians(35.0) and lag < 2.5:
                        if observed_angle >= math.degrees(target_rad) - 3.0:
                            return result
        return result

    def pour_around_spout(
        self,
        arm: str,
        spout_offset_local: Vec3,
        cup_rim_target: Vec3,
        max_tilt_rad: float,
        *,
        tilt_axis: Vec3 = (0.0, 1.0, 0.0),
        stop_predicate: Callable[[], bool] | None = None,
    ) -> MotionResult:
        tool = self.runtime.arms[arm]
        upright = tool.tcp_quat()
        ik_tolerance = 0.0045 if self.runtime.dual else None
        n = max(1, math.ceil(abs(max_tilt_rad) / 0.07))
        result = MotionResult(True)
        interrupted = False
        reached = 0
        unreachable = False
        for index in range(1, n + 1):
            if tool.gripper_width() < 0.008:
                return MotionResult(False, "GRIP_LOST")
            position, orientation = pose_about_spout(
                cup_rim_target, spout_offset_local, upright, tilt_axis, max_tilt_rad * index / n
            )
            result = self.move_pose(
                arm,
                position,
                orientation,
                steps=20,
                position_tolerance_m=0.009,
                ik_position_tolerance_m=ik_tolerance,
            )
            if not result.success:
                if result.error_code != "UNREACHABLE":
                    return result
                unreachable = abs(reached * max_tilt_rad / n) < 1.40
                break
            reached = index
            if stop_predicate is not None and index % 2 == 0 and stop_predicate():
                interrupted = True
                break
        if not interrupted and not unreachable:
            for index in range(54 if self.runtime.dual else 42):
                if tool.gripper_width() < 0.008:
                    return MotionResult(False, "GRIP_LOST")
                _, reason = self.guarded_steps(
                    15, self.limits.max_wrist_force_n, self.limits.max_wrist_torque_nm
                )
                if reason is not None:
                    return MotionResult(False, reason)
                if stop_predicate is not None and index % 3 == 0 and stop_predicate():
                    interrupted = True
                    break
        for index in range(reached - 1, -1, -1):
            if tool.gripper_width() < 0.008:
                return MotionResult(False, "GRIP_LOST")
            position, orientation = pose_about_spout(
                cup_rim_target, spout_offset_local, upright, tilt_axis, max_tilt_rad * index / n
            )
            result = self.move_pose(
                arm,
                position,
                orientation,
                steps=12,
                position_tolerance_m=0.009,
                ik_position_tolerance_m=ik_tolerance,
            )
            if not result.success:
                return result
        if tool.gripper_width() < 0.008:
            return MotionResult(False, "GRIP_LOST")
        if unreachable:
            return MotionResult(False, "UNREACHABLE")
        return MotionResult(False, "POUR_VISUAL_INTERRUPT") if interrupted else result

    def compliant_insert(
        self,
        arm: str,
        entry_pos: Vec3,
        insert_axis: Vec3,
        quat: Quat,
        target_depth_m: float,
        *,
        compliant: bool = True,
        spiral_max_radius_m: float = 0.0085,
        max_force_n: float = 18.0,
        max_retries: int = 3,
        depth_feedback: Callable[[], float] | None = None,
    ) -> MotionResult:
        axis = unit(insert_axis)
        entry = np.asarray(entry_pos)
        kinematics = self.runtime.arms[arm]
        required_depth = min(0.0125, target_depth_m)

        def measured_depth() -> float:
            if depth_feedback is not None:
                return depth_feedback()
            return float(np.dot(np.asarray(kinematics.tcp_position()) - entry, axis))

        if not compliant:
            result = self.move_pose(
                arm,
                vector(entry + target_depth_m * axis),
                quat,
                max_force_n=max_force_n,
                position_tolerance_m=0.0015,
            )
            if result.success and measured_depth() < required_depth:
                return MotionResult(False, "INSERTION_DEPTH_NOT_VERIFIED")
            return result

        euclid = np.eye(3)[int(np.argmin(np.abs(axis)))]
        side = unit(np.cross(axis, euclid))
        other = np.cross(axis, side)

        free_force = self.force_world(arm)
        free_torque = np.asarray(self.runtime.wrist_wrench(arm)[3:])

        def axial_load() -> float:
            return -float((self.force_world(arm) - free_force) @ axis)

        def encountered() -> bool:
            residual = self.force_world(arm) - free_force
            torque = np.asarray(self.runtime.wrist_wrench(arm)[3:]) - free_torque
            return float(np.linalg.norm(residual)) >= 0.70 or float(np.linalg.norm(torque)) >= 0.025

        def engaged() -> bool:
            return axial_load() >= 3.0

        contact_seen = False
        for probe_depth in np.linspace(-0.011, 0.002, 18):
            touched = self.move_pose(
                arm,
                vector(entry + probe_depth * axis),
                quat,
                steps=38,
                max_force_n=max_force_n,
                allow_contact=True,
                contact_reached=engaged,
            )
            if not touched.success:
                return touched
            contact_seen |= encountered()
            if axial_load() >= 2.8:
                break

        engaged_position = None
        stall = 0
        for attempt in range(max_retries + 1):
            for index in range(72):
                if kinematics.gripper_width() < 0.010:
                    return MotionResult(False, "GRIP_LOST")
                depth_now = measured_depth()
                if depth_now >= required_depth and contact_seen:
                    return MotionResult(True)
                tool_position = np.asarray(kinematics.tcp_position())
                if depth_now >= 0.0025 and axial_load() < 6.5:
                    engaged_position = tool_position - axis * float((tool_position - entry) @ axis)
                phase = 2.0 * math.pi * index / 18.0 + attempt * (math.pi / 4.0)
                radius = spiral_max_radius_m * index / 71.0
                spiral = radius * (math.cos(phase) * side + math.sin(phase) * other)
                force = self.force_world(arm)
                lateral = force - np.dot(force, axis) * axis
                if float(np.linalg.norm(lateral)) > 10.0:
                    break
                correction = np.clip(0.00015 * lateral, -0.0014, 0.0014)
                level = float((tool_position - entry) @ axis)
                advance = 0.0016 if axial_load() < 6.0 else 0.0005
                depth = min(target_depth_m + 0.004, max(-0.001, level) + advance)
                center = entry + spiral if engaged_position is None else engaged_position
                self.compliance_iterations += 1
                result = self.move_pose(
                    arm,
                    vector(center + depth * axis + correction),
                    quat,
                    steps=32,
                    max_force_n=max_force_n,
                    allow_contact=True,
                )
                if not result.success:
                    return result
                contact_seen |= encountered()
                depth_after = measured_depth()
                if depth_after >= required_depth and contact_seen:
                    return result
                if engaged_position is not None:
                    stall = stall + 1 if depth_after - depth_now < 0.0002 else 0
                    if stall >= 5:
                        break
            if attempt < max_retries:
                engaged_position, stall = None, 0
                retract = entry - 0.006 * axis
                result = self.move_pose(arm, vector(retract), quat, max_force_n=max_force_n)
                if not result.success:
                    return result
                adjust = axis_rotation(axis, math.radians((-1) ** attempt * 1.5))
                quat = multiply_quaternions(adjust, quat)
        return MotionResult(False, "INSERTION_JAMMED")

    def end_support(self) -> None:
        if self._support is not None:
            self._support = None
            self.runtime.set_support_step_hook(None)

    def _regulate_support(self) -> None:
        support = self._support
        if support is None:
            return
        force_n, _ = self.runtime.wrist_norms(support.arm)
        elapsed = self.runtime.mj_step_count - support.last_update_step
        if force_n > 10.5 and elapsed >= 2:
            change_m = 0.0005
        elif force_n <= 10.5 and elapsed >= 12:
            downforce = self.force_world(support.arm)[2]
            if downforce < 2.0:
                change_m = -0.00025
            elif downforce < support.pressure_floor_n:
                change_m = -0.0001
            else:
                return
        else:
            return

        x, y, z = support.point
        height = float(
            np.clip(
                z + change_m, support.contact_height_m - 0.006, support.contact_height_m + 0.035
            )
        )
        support.last_update_step = self.runtime.mj_step_count
        if height == z:
            return
        tool = self.runtime.arms[support.arm]
        actuators = tool.actuator_ids
        goal = tool.solve_ik(
            (x, y, height),
            support.orientation,
            start_q=self.runtime.data.ctrl[actuators],
            max_iters=24,
            position_tolerance_m=0.00005,
            orientation_tolerance_deg=0.5,
            allow_approximate=False,
        )
        if goal is not None:
            self.runtime.data.ctrl[actuators] = goal
            support.point = (x, y, height)

    def _drive_socket_ik(
        self,
        arm: str,
        position: Vec3,
        goal: np.ndarray,
        *,
        max_force_n: float,
        clearance_z: float | None = None,
    ) -> MotionResult:
        """Execute a preselected socket IK branch under the normal physical guards."""
        robot = self.runtime.arms[arm]
        start = robot.q.copy()
        if not self.runtime.arm_path_has_clearance(arm, start, goal, 0.034):
            return MotionResult(False, "UNREACHABLE")
        dt = float(self.runtime.model.opt.timestep)
        delta = goal - start
        samples = max(32, math.ceil(1.5 * float(np.max(np.abs(delta))) / (0.95 * dt)))
        force_limit = min(max_force_n, self.limits.max_wrist_force_n)
        moved = 0
        for index in range(1, samples + 1):
            fraction = index / samples
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            self.runtime.data.ctrl[robot.actuator_ids] = start + smooth * delta
            count, block = self.guarded_steps(1, force_limit, self.limits.max_wrist_torque_nm)
            moved += count
            if block is not None:
                return MotionResult(False, block, physics_steps=moved)
            if robot.gripper_width() < 0.010:
                return MotionResult(False, "GRIP_LOST", physics_steps=moved)
            if clearance_z is not None and robot.tcp_position()[2] < clearance_z:
                self.runtime.data.ctrl[robot.actuator_ids] = robot.q
                return MotionResult(False, "SOCKET_TRANSFER_LOW", physics_steps=moved)
        error = math.dist(position, robot.tcp_position())
        if error > 0.0035:
            count, block = self.guarded_steps(90, force_limit, self.limits.max_wrist_torque_nm)
            moved += count
            if block is not None:
                return MotionResult(False, block, physics_steps=moved)
            error = math.dist(position, robot.tcp_position())
        reached = error <= 0.005
        return MotionResult(
            reached, None if reached else "POSE_TOLERANCE_EXCEEDED", error, physics_steps=moved
        )

    def move_socket_column(self, arm: str, entry: Vec3, quat: Quat) -> MotionResult:
        """Find a continuous inverse-kinematics branch from the lowest pin pose upward."""
        robot = self.runtime.arms[arm]
        initial = robot.tcp_position()
        high_z = max(initial[2] + 0.035, entry[2] + 0.145)
        raised = self.move_line(
            arm, (initial[0], initial[1], high_z), robot.tcp_quat(), require_grip=True
        )
        if not raised.success:
            return raised

        x, y, surface = entry
        workspace = self.limits.workspace
        low_z, approach_z = surface - 0.017, surface + 0.016
        if not (
            workspace.x_min <= x <= workspace.x_max
            and workspace.y_min <= y <= workspace.y_max
            and workspace.z_min <= low_z <= approach_z <= high_z <= workspace.z_max
        ):
            return MotionResult(False, "WORKSPACE_BOUND_EXCEEDED")
        measured = robot.q.copy()
        rng = np.random.default_rng(42)
        extra_seeds = rng.uniform(robot.lower, robot.upper, (18, 7))
        samples = [measured, np.zeros_like(measured), *extra_seeds]
        heights = [low_z, surface, approach_z]
        heights.extend(float(z) for z in np.linspace(approach_z, high_z, 13)[1:])
        plans: list[tuple[float, list[tuple[Vec3, np.ndarray]]]] = []
        for seed in samples:
            waypoints: list[tuple[Vec3, np.ndarray]] = []
            previous = seed
            for index, height in enumerate(heights):
                position = (x, y, height)
                solved = robot.solve_ik(
                    position,
                    quat,
                    start_q=previous,
                    max_iters=170 if index == 0 else 65,
                    position_tolerance_m=0.0011,
                    orientation_tolerance_deg=2.5,
                    allow_approximate=False,
                )
                if solved is None:
                    break
                if index > 0 and (
                    float(np.max(np.abs(solved - previous))) > 0.32
                    or not self.runtime.arm_path_has_clearance(arm, solved, previous, 0.036)
                ):
                    break
                waypoints.append((position, solved))
                previous = solved
            if len(waypoints) != len(heights):
                continue
            final = waypoints[-1][1]
            if not self.runtime.arm_path_has_clearance(arm, measured, final, 0.034):
                continue
            distance = float(np.max(np.abs(final - measured)))
            plans.append((distance, waypoints[2:]))
        if not plans:
            return MotionResult(False, "UNREACHABLE")

        _, planned = min(plans, key=lambda path: path[0])
        for index, (position, goal) in enumerate(reversed(planned)):
            moved = self._drive_socket_ik(
                arm,
                position,
                goal,
                max_force_n=self.limits.max_wrist_force_n,
                clearance_z=surface + 0.070 if index == 0 else None,
            )
            if not moved.success:
                return moved
        return moved

    def stabilize_surface(
        self,
        arm: str,
        target_pos: Vec3,
        *,
        target_downforce_n: float = 4.0,
        max_force_n: float = 14.0,
        nearby_surface_z_m: float | None = None,
        pressure_floor_n: float = 3.2,
        orientation: Quat = DOWNWARD_QUAT,
    ) -> MotionResult:
        self.end_support()
        target = np.asarray(target_pos)
        result = self.move_pose(arm, vector(target + [0.0, 0.0, 0.11]), orientation)
        if not result.success:
            return result

        def downforce_reached() -> bool:
            return float(self.force_world(arm)[2]) >= target_downforce_n

        fine_start = 0.02
        if nearby_surface_z_m is not None:
            fine_start = min(0.105, max(fine_start, nearby_surface_z_m - target[2] + 0.02))
        coarse_steps = max(1, math.ceil((0.11 - fine_start) / 0.005))
        fine_steps = math.ceil((fine_start + 0.010) / 0.0004)
        offsets = np.concatenate(
            (
                np.linspace(0.11, fine_start, coarse_steps + 1)[1:],
                np.linspace(fine_start, -0.010, fine_steps + 1)[1:],
            )
        )
        for offset in offsets:
            result = self.move_pose(
                arm,
                vector(target + [0.0, 0.0, float(offset)]),
                orientation,
                steps=24,
                max_force_n=max_force_n,
                allow_contact=True,
                contact_reached=downforce_reached,
                ik_position_tolerance_m=0.000045 if offset <= fine_start else None,
            )
            if not result.success:
                return result
            if not downforce_reached():
                continue
            x, y, z = self.runtime.arms[arm].tcp_position()
            relief = (x, y, z + 0.00018)
            unloaded = self.move_pose(
                arm,
                relief,
                orientation,
                steps=14,
                max_force_n=max_force_n,
                ik_position_tolerance_m=0.000045,
                allow_contact=True,
            )
            if unloaded.success:
                self._support = _SupportHold(
                    arm, relief, orientation, z, self.runtime.mj_step_count, pressure_floor_n
                )
                self.runtime.set_support_step_hook(self._regulate_support)
            return unloaded
        return MotionResult(False, "STABILIZE_CONTACT_NOT_FOUND")
