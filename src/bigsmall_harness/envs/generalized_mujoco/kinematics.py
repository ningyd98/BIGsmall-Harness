"""Franka 7-DoF 数值逆运动学与关节位置伺服（仿真执行层）。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

DOWNWARD_QUAT = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)


@dataclass(frozen=True)
class MotionResult:
    success: bool
    error_code: str | None = None
    position_error_m: float = 0.0
    orientation_error_deg: float = 0.0
    physics_steps: int = 0
    waypoints: int = 0


def _rotation_error(target_quat: np.ndarray, site_xmat: np.ndarray) -> np.ndarray:
    current = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(current, site_xmat.reshape(9))
    inverse = current * np.array([1.0, -1.0, -1.0, -1.0])
    difference = np.empty(4, dtype=np.float64)
    mujoco.mju_mulQuat(difference, target_quat, inverse)
    if difference[0] < 0:
        difference *= -1.0
    sine = float(np.linalg.norm(difference[1:]))
    if sine < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sine, float(difference[0]))
    return difference[1:] * (angle / sine)


class ArmKinematics:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        arm: str,
        prefix: str,
        site_name: str,
        actuator_names: tuple[str, ...],
        gripper_actuators: tuple[int, int],
        step_physics: Callable[[int], int] | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self._step_physics = step_physics
        self.arm = arm
        self.site_id = model.site(site_name).id
        self.joint_ids = tuple(model.joint(f"{prefix}joint{i}").id for i in range(1, 8))
        self.qpos_adr = np.array(
            [model.jnt_qposadr[joint_id] for joint_id in self.joint_ids], dtype=int
        )
        self.dof_adr = np.array(
            [model.jnt_dofadr[joint_id] for joint_id in self.joint_ids], dtype=int
        )
        self.lower = (
            np.array([model.jnt_range[joint_id, 0] for joint_id in self.joint_ids], dtype=float)
            + 0.002
        )
        self.upper = (
            np.array([model.jnt_range[joint_id, 1] for joint_id in self.joint_ids], dtype=float)
            - 0.002
        )
        self.actuator_ids = np.array(
            [model.actuator(name).id for name in actuator_names], dtype=int
        )
        self.gripper_ids = gripper_actuators
        self.finger_qpos = np.array(
            [
                model.jnt_qposadr[model.joint(f"{prefix}finger_left_joint").id],
                model.jnt_qposadr[model.joint(f"{prefix}finger_right_joint").id],
            ],
            dtype=int,
        )
        self._scratch = mujoco.MjData(model)

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.qpos_adr], dtype=float)

    def tcp_position(self) -> tuple[float, float, float]:
        position = self.data.site_xpos[self.site_id]
        return (float(position[0]), float(position[1]), float(position[2]))

    def tcp_quat(self) -> tuple[float, float, float, float]:
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id].reshape(9))
        return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))

    def gripper_width(self) -> float:
        left = float(self.data.qpos[self.finger_qpos[0]])
        right = float(self.data.qpos[self.finger_qpos[1]])
        return left + right + 0.004

    def gripper_has_load(self) -> bool:
        commanded_gap = (
            float(self.data.ctrl[self.gripper_ids[0]] + self.data.ctrl[self.gripper_ids[1]]) + 0.004
        )
        return self.gripper_width() - commanded_gap >= 0.003

    def set_gripper(self, opening_m: float) -> None:
        target = max(0.0, min(0.04, (opening_m - 0.004) / 2.0))
        self.data.ctrl[self.gripper_ids[0]] = target
        self.data.ctrl[self.gripper_ids[1]] = target

    def solve_ik(
        self,
        target_position: tuple[float, float, float],
        target_quat: tuple[float, float, float, float] = DOWNWARD_QUAT,
        *,
        start_q: np.ndarray | None = None,
        max_iters: int = 80,
        position_tolerance_m: float = 0.002,
        orientation_tolerance_deg: float = 4.0,
        allow_approximate: bool = True,
    ) -> np.ndarray | None:
        desired = np.asarray(target_position, dtype=float)
        quat = np.asarray(target_quat, dtype=float)
        quat = quat / np.linalg.norm(quat)
        scratch = self._scratch
        scratch.qpos[:] = self.data.qpos
        if start_q is not None:
            scratch.qpos[self.qpos_adr] = np.clip(start_q, self.lower, self.upper)
        best: tuple[float, np.ndarray] | None = None
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        for _ in range(max_iters):
            mujoco.mj_forward(self.model, scratch)
            position_error = desired - scratch.site_xpos[self.site_id]
            rotation_error = _rotation_error(quat, scratch.site_xmat[self.site_id])
            position_norm = float(np.linalg.norm(position_error))
            rotation_norm = float(np.linalg.norm(rotation_error))
            score = position_norm + 0.08 * rotation_norm
            if best is None or score < best[0]:
                best = (score, np.array(scratch.qpos[self.qpos_adr], copy=True))
            if position_norm <= position_tolerance_m and rotation_norm <= math.radians(
                orientation_tolerance_deg
            ):
                return np.array(scratch.qpos[self.qpos_adr], copy=True)
            jacp.fill(0.0)
            jacr.fill(0.0)
            mujoco.mj_jacSite(self.model, scratch, jacp, jacr, self.site_id)
            weight = 0.22
            jacobian = np.vstack((jacp[:, self.dof_adr], weight * jacr[:, self.dof_adr]))
            error = np.concatenate((position_error, weight * rotation_error))
            damping = 0.03
            step = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(6), error
            )
            scratch.qpos[self.qpos_adr] = np.clip(
                scratch.qpos[self.qpos_adr] + np.clip(step, -0.10, 0.10),
                self.lower,
                self.upper,
            )
        return best[1] if allow_approximate and best is not None and best[0] < 0.05 else None

    def move_to(
        self,
        target_position: tuple[float, float, float],
        target_quat: tuple[float, float, float, float] = DOWNWARD_QUAT,
        *,
        speed_rad_s: float = 1.1,
        timeout_s: float = 7.0,
        position_tolerance_m: float = 0.0035,
        substeps: int = 4,
    ) -> MotionResult:
        data = self.data
        dt = float(self.model.opt.timestep) * substeps
        target = np.asarray(target_position, dtype=float)
        quat = np.asarray(target_quat, dtype=float)
        quat = quat / np.linalg.norm(quat)
        start = self.q
        candidates = [
            self.solve_ik(
                (float(target[0]), float(target[1]), float(target[2])),
                (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                start_q=seed,
                max_iters=90,
                position_tolerance_m=0.0012,
                orientation_tolerance_deg=3.0,
            )
            for seed in (np.zeros(7, dtype=float), start)
        ]
        valid = [candidate for candidate in candidates if candidate is not None]
        if not valid:
            return MotionResult(False, "UNREACHABLE")
        goal = min(valid, key=lambda candidate: float(np.max(np.abs(candidate - start))))
        path = float(np.max(np.abs(goal - start)))
        duration = max(0.25, path / max(0.2, speed_rad_s))
        max_cycles = max(1, int(timeout_s / max(dt, 0.01)))
        steps = 0
        data.ctrl[self.actuator_ids] = start
        cycles = min(max_cycles, max(1, int(duration / dt)))
        for index in range(cycles):
            fraction = min(1.0, (index + 1) / cycles)
            smooth = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
            command = start + (goal - start) * smooth
            data.ctrl[self.actuator_ids] = np.clip(command, self.lower, self.upper)
            steps += self._advance(substeps)
        # 保持目标关节位置，让位置伺服吸收重力与负载下垂。
        for _ in range(3):
            data.ctrl[self.actuator_ids] = np.clip(goal, self.lower, self.upper)
            steps += self._advance(max(2, int(0.20 / float(self.model.opt.timestep))))
            current = np.asarray(self.tcp_position())
            if float(np.linalg.norm(target - current)) <= position_tolerance_m:
                break
        current = np.asarray(self.tcp_position())
        position_error = float(np.linalg.norm(target - current))
        orientation_error = float(
            np.degrees(np.linalg.norm(_rotation_error(quat, data.site_xmat[self.site_id])))
        )
        succeeded = position_error <= 0.012
        return MotionResult(
            succeeded,
            None if succeeded else "POSITION_TOLERANCE_EXCEEDED",
            round(position_error, 6),
            round(orientation_error, 3),
            steps,
            cycles,
        )

    def _advance(self, steps: int) -> int:
        if self._step_physics is not None:
            return self._step_physics(steps)
        if steps:
            mujoco.mj_step(self.model, self.data, nstep=steps)
        return steps

    def step_settle(self, duration_s: float) -> int:
        steps = max(0, int(round(duration_s / float(self.model.opt.timestep))))
        return self._advance(steps)

    def servo_to(
        self,
        target_position: tuple[float, float, float],
        *,
        target_quat: tuple[float, float, float, float] = DOWNWARD_QUAT,
        substeps: int = 4,
    ) -> bool:
        """单周期 IK 伺服：只推进真实物理 0.02 s，适合 10–20 Hz 闭环。"""
        goal = self.solve_ik(
            target_position,
            target_quat,
            start_q=self.q,
            max_iters=30,
            position_tolerance_m=0.006,
            orientation_tolerance_deg=6.0,
        )
        if goal is None:
            return False
        self.data.ctrl[self.actuator_ids] = np.clip(goal, self.lower, self.upper)
        self._advance(max(1, substeps))
        return True

    def hold_current(self, duration_s: float = 0.1) -> None:
        self.data.ctrl[self.actuator_ids] = self.q
        self.step_settle(duration_s)


def make_arm_kinematics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    arm: str,
    site_name: str,
    actuator_names: tuple[str, ...],
    gripper_actuators: tuple[int, int],
    step_physics: Callable[[int], int] | None = None,
) -> ArmKinematics:
    prefix = "" if arm == "single" else f"{arm}_"
    return ArmKinematics(
        model,
        data,
        arm=arm,
        prefix=prefix,
        site_name=site_name,
        actuator_names=actuator_names,
        gripper_actuators=gripper_actuators,
        step_physics=step_physics,
    )
