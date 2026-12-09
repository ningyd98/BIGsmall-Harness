"""Core 9 场景运行时：渲染、IK、抓取焊接与场景状态查询。

此模块是仿真执行层；在线观测组装在 ``observation.py``，离线判定在
``suite`` 模块末尾，二者不向在线策略暴露真值字段。
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from bigsmall_harness.envs.generalized_mujoco.kinematics import (
    DOWNWARD_QUAT,
    ArmKinematics,
    make_arm_kinematics,
)
from bigsmall_harness.envs.generalized_mujoco.scene_builder import BuiltScene
from bigsmall_harness.schemas import CameraFramePayload


@dataclass(frozen=True)
class RenderedCamera:
    camera_id: str
    rgb: np.ndarray
    depth: np.ndarray | None
    intrinsics: tuple[float, float, float, float]
    camera_to_world: tuple[float, ...]


def _encode_png(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def segment_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> float:
    """三维线段最小距离（Ericson 算法）。"""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(p1 - p2))
    if a <= 1e-12:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(d1 @ r)
        if e <= 1e-12:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(d1 @ d2)
            denominator = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denominator)) if denominator > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def _quat_inverse(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat * np.array([1.0, -1.0, -1.0, -1.0]), dtype=float)


class SceneRuntime:
    def __init__(
        self,
        built: BuiltScene,
        *,
        width: int = 384,
        height: int = 288,
        depth_noise_m: float = 0.0,
        depth_dropout: float = 0.0,
        platform_speed_m_s: float | None = None,
    ) -> None:
        self.built = built
        self.model = built.model
        self.data = mujoco.MjData(self.model)
        self.width = width
        self.height = height
        self._depth_noise_m = float(depth_noise_m)
        self._depth_dropout = float(depth_dropout)
        self._platform_speed_m_s = (
            float(platform_speed_m_s)
            if platform_speed_m_s is not None
            else float(built.special.get("platform_speed_m_s", 0.03))
        )
        self._noise_rng = np.random.default_rng(built.spec.seed)
        self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.disable_depth_rendering()
        self.arms: dict[str, ArmKinematics] = {
            arm: make_arm_kinematics(
                self.model,
                self.data,
                arm=arm,
                site_name=f"{'' if arm == 'single' else arm + '_'}tcp",
                actuator_names=built.arm_actuator_names[arm],
                gripper_actuators=built.gripper_actuators[arm],
            )
            for arm in built.arm_sites
        }
        self._holding: dict[str, str | None] = {arm: None for arm in self.arms}
        self._initial_object_positions: dict[str, np.ndarray] = {}
        self._initial_object_quats: dict[str, np.ndarray] = {}
        self._initial_drawer_qpos = 0.0
        self._attachment_relpose: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._fault_slip = False
        self._compound_fault_pending = False
        self._compound_fault_fired = False
        self._collision_events: list[dict[str, Any]] = []
        self._arm_collision_events: list[dict[str, Any]] = []
        self._last_step_contacts: set[tuple[str, str]] = set()
        self._object_dofs: dict[str, np.ndarray] = {}
        self.mj_step_count = 0
        self.hold_steps = 0
        self.render_frames = 0
        self.min_clearance_m = 1.0
        self.workpiece_slid_out = False
        self.tracking_active = False
        self.workpiece_picked = False
        self.slide_out_events: list[dict[str, Any]] = []
        self.x_exit_bound = 0.58
        for entity_id in built.object_body_names:
            body = self.model.body(entity_id)
            joint_id = int(body.jntadr[0])
            start = int(self.model.jnt_dofadr[joint_id])
            dofs = np.arange(start, start + 6)
            self._object_dofs[entity_id] = dofs
        self._reset()

    @property
    def dual(self) -> bool:
        return "left" in self.arms and "right" in self.arms

    @property
    def holding_any(self) -> bool:
        return any(value is not None for value in self._holding.values())

    @property
    def collision_events(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._collision_events)

    @property
    def arm_collision_events(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._arm_collision_events)

    @property
    def holding_object(self) -> str | None:
        for value in self._holding.values():
            if value is not None:
                return value
        return None

    def _reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _arm, kinematics in self.arms.items():
            self.data.ctrl[kinematics.actuator_ids] = kinematics.q
            kinematics.set_gripper(0.08)
        if self.built.drawer_joint:
            address = self.model.jnt_qposadr[self.model.joint(self.built.drawer_joint).id]
            self.data.qpos[address] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._initial_object_positions = {
            eid: np.array(self.data.xpos[self.model.body(eid).id], copy=True)
            for eid in self.built.object_body_names
        }
        self._initial_object_quats = {
            eid: np.array(self.data.xquat[self.model.body(eid).id], copy=True)
            for eid in self.built.object_body_names
        }
        if self.built.drawer_joint:
            address = self.model.jnt_qposadr[self.model.joint(self.built.drawer_joint).id]
            self._initial_drawer_qpos = float(self.data.qpos[address])
        if self.built.platform_joint:
            self.data.ctrl[self.model.actuator("platform_act").id] = self._platform_speed_m_s
        # 让初始物体稳定贴桌。
        for _ in range(60):
            mujoco.mj_step(self.model, self.data)
            self.mj_step_count += 1
        # 收臂到桌面侧后方，避免初始连杆遮挡 overhead 相机。
        for arm in self.arms:
            home = (0.08, -0.18, 0.72)
            if self.dual:
                home = (0.08, -0.60 if arm == "left" else 0.60, 0.72)
            result = self.move(arm, home)
            if not result.success:
                self.move(arm, (0.22, -0.30 if arm in {"single", "left"} else 0.30, 0.60))
            self.wait(0.05)
        self._holding = {arm: None for arm in self.arms}
        for eq_id in range(self.model.neq):
            self.data.eq_active[eq_id] = 0
        self._collision_events.clear()
        self._compound_fault_pending = bool(self.built.special.get("compound_fault"))
        self._compound_fault_fired = False

    # ------------------------------------------------------------------ 渲染
    def _intrinsics(self, camera_name: str) -> tuple[float, float, float, float]:
        fovy = float(self.model.cam_fovy[self.model.camera(camera_name).id])
        fy = self.height / (2.0 * math.tan(math.radians(fovy) / 2.0))
        return (fy, fy, self.width / 2.0, self.height / 2.0)

    def _camera_transform(self, camera_id: int) -> tuple[float, ...]:
        rotation = np.asarray(self.data.cam_xmat[camera_id], dtype=float).reshape(3, 3)
        # MuJoCo 相机看向 -Z、图像 v 向下；转换为 +Z 前向、v 向下的光学坐标系。
        optical = rotation @ np.diag([1.0, -1.0, -1.0])
        transform = np.eye(4, dtype=float)
        transform[:3, :3] = optical
        transform[:3, 3] = np.asarray(self.data.cam_xpos[camera_id], dtype=float)
        return tuple(float(value) for value in transform.reshape(-1))

    def render_camera(self, camera_id: str, *, with_depth: bool = True) -> RenderedCamera:
        camera = self.model.camera(camera_id)
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera=camera.id)
        rgb = self._renderer.render().copy()
        self.render_frames += 1
        depth: np.ndarray | None = None
        if with_depth:
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self.data, camera=camera.id)
            raw_depth = self._renderer.render().copy()
            self.render_frames += 1
            self._renderer.disable_depth_rendering()
            depth = np.where(raw_depth < 10.0, raw_depth, 0.0).astype(np.float32)
            if self._depth_noise_m > 0.0:
                valid = depth > 0
                depth[valid] = np.maximum(
                    0.0,
                    depth[valid]
                    + self._noise_rng.normal(0.0, self._depth_noise_m, int(valid.sum())),
                )
            if self._depth_dropout > 0.0:
                depth[self._noise_rng.random(depth.shape) < self._depth_dropout] = 0.0
        return RenderedCamera(
            camera_id=camera_id,
            rgb=rgb,
            depth=depth,
            intrinsics=self._intrinsics(camera_id),
            camera_to_world=self._camera_transform(camera.id),
        )

    def arm_mask(self) -> np.ndarray:
        option = mujoco.MjvOption()
        option.geomgroup[:] = 0
        option.geomgroup[3] = 1
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(
            self.data,
            camera=self.model.camera(self.built.cam_names["overhead_rgbd"]).id,
            scene_option=option,
        )
        image = self._renderer.render().copy()
        self.render_frames += 1
        mask = (image.max(axis=2) > 8).astype(np.uint8) * 255
        return np.asarray(mask, dtype=np.uint8)

    def camera_payload(self, camera_id: str) -> CameraFramePayload:
        rendered = self.render_camera(camera_id, with_depth=camera_id == "overhead_rgbd")
        depth_b64 = (
            base64.b64encode(rendered.depth.tobytes()).decode("ascii")
            if rendered.depth is not None
            else None
        )
        return CameraFramePayload(
            camera_id=camera_id,
            width=self.width,
            height=self.height,
            rgb_png_base64=_encode_png(rendered.rgb),
            depth_float32_base64=depth_b64,
            intrinsics=rendered.intrinsics,
            camera_to_world=rendered.camera_to_world,
            calibration_version=f"mujoco-v13-{self.built.spec.scene_id.lower()}",
        )

    def _check_workpiece_exit(self) -> None:
        if (
            self.built.spec.scene_id != "S-C1"
            or self.workpiece_slid_out
            or self._platform_speed_m_s <= 0.035
            or self._holding.get("single") == "red_workpiece"
            or self.tracking_active
            or self.workpiece_picked
        ):
            return
        if "red_workpiece" not in self.built.object_body_names:
            return
        position = self.object_position("red_workpiece")
        effective_bound = (
            self.x_exit_bound - 0.03 if self._platform_speed_m_s > 0.035 else self.x_exit_bound
        )
        if float(position[0]) <= effective_bound:
            return
        self.workpiece_slid_out = True
        self.slide_out_events.append(
            {
                "sim_time_s": round(float(self.data.time), 5),
                "x_m": round(float(position[0]), 5),
                "bound_m": effective_bound,
            }
        )
        body = self.model.body("red_workpiece")
        joint_id = int(body.jntadr[0])
        qpos_adr = int(self.model.jnt_qposadr[joint_id])
        dof_adr = int(self.model.jnt_dofadr[joint_id])
        self.data.qpos[qpos_adr : qpos_adr + 3] = np.array(
            [float(position[0]) + 0.08, float(position[1]), -0.08]
        )
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    @property
    def platform_speed_m_s(self) -> float:
        return self._platform_speed_m_s

    def telemetry(self) -> dict[str, Any]:
        return {
            "mj_step_count": int(self.mj_step_count),
            "hold_steps": int(self.hold_steps),
            "render_frames": int(self.render_frames),
            "min_clearance_m": round(float(self.min_clearance_m), 6),
        }

    # ------------------------------------------------------------------ 状态
    def object_position(self, entity_id: str) -> np.ndarray:
        return np.asarray(self.data.xpos[self.model.body(entity_id).id], dtype=float)

    def object_quat(self, entity_id: str) -> np.ndarray:
        return np.asarray(self.data.xquat[self.model.body(entity_id).id], dtype=float)

    def object_geom_size(self, entity_id: str) -> np.ndarray:
        geom = self.model.geom(f"{entity_id}_geom")
        size = np.asarray(geom.size, dtype=float)
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            return size
        if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return np.array([size[0], size[0], size[1]], dtype=float)
        return size

    def object_top(self, entity_id: str) -> float:
        return float(self.object_position(entity_id)[2] + self.object_geom_size(entity_id)[2])

    def arm_state(self, arm: str) -> dict[str, Any]:
        kinematics = self.arms[arm]
        return {
            "arm_id": arm,
            "tcp_pose": list(kinematics.tcp_position()),
            "gripper_width_m": round(kinematics.gripper_width(), 5),
            "holding": self._holding[arm] is not None,
        }

    def _arm_capsules(self, arm: str) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
        prefix = f"{arm}_"
        body_names = [f"{prefix}link{i}" for i in range(1, 7)] + [f"{prefix}hand"]
        points = [
            np.asarray(self.data.xpos[self.model.body(name).id], dtype=float) for name in body_names
        ]
        fingers = [
            np.asarray(self.data.xpos[self.model.body(f"{prefix}finger_{side}").id], dtype=float)
            for side in ("left", "right")
        ]
        hand = points[-1]
        segments: list[tuple[np.ndarray, np.ndarray, float]] = []
        for start, end, radius in zip(
            points[:-1], points[1:], (0.025, 0.023, 0.021, 0.020, 0.018, 0.017), strict=False
        ):
            segments.append((start, end, radius))
        for finger in fingers:
            segments.append((hand, finger, 0.018))
        return tuple(segments)

    def min_arm_capsule_distance(self) -> float:
        if not self.dual:
            return 1.0
        return float(
            min(
                segment_segment_distance(a0, a1, b0, b1)
                for a0, a1, _ in self._arm_capsules("left")
                for b0, b1, _ in self._arm_capsules("right")
            )
        )

    def min_arm_distance_m(self) -> float:
        if not self.dual:
            return 1.0
        left_tcp = np.asarray(self.arms["left"].tcp_position())
        right_tcp = np.asarray(self.arms["right"].tcp_position())
        return float(np.linalg.norm(left_tcp - right_tcp))

    def move_both(
        self,
        left_target: tuple[float, float, float],
        right_target: tuple[float, float, float],
        *,
        quat: tuple[float, float, float, float] = DOWNWARD_QUAT,
        handover: bool = False,
        max_cycles: int = 100,
        enforce_clearance: bool = True,
    ) -> tuple[bool, float]:
        if not self.dual:
            return False, 1.0
        goals = {}
        for arm, target in (("left", left_target), ("right", right_target)):
            goal = self.arms[arm].solve_ik(target, quat, start_q=self.arms[arm].q)
            if goal is None:
                return False, self.min_arm_capsule_distance()
            goals[arm] = goal
        starts = {arm: self.arms[arm].q.copy() for arm in goals}
        path = max(float(np.max(np.abs(goals[arm] - starts[arm]))) for arm in goals)
        cycles = min(max_cycles, max(8, int(path / 0.035)))
        minimum = 1.0
        for index in range(cycles):
            fraction = min(1.0, (index + 1) / cycles)
            smooth = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
            for arm in goals:
                command = starts[arm] + (goals[arm] - starts[arm]) * smooth
                self.data.ctrl[self.arms[arm].actuator_ids] = np.clip(
                    command, self.arms[arm].lower, self.arms[arm].upper
                )
            mujoco.mj_step(self.model, self.data, nstep=4)
            self.mj_step_count += 4
            self._clamp_object_velocities()
            self._record_contacts()
            self._check_workpiece_exit()
            separation = self.min_arm_capsule_distance()
            self.min_clearance_m = min(self.min_clearance_m, separation)
            minimum = min(minimum, separation)
            threshold = 0.020 if handover else 0.040
            if enforce_clearance and minimum < threshold:
                return False, minimum
        return True, minimum

    # ------------------------------------------------------------------ 动作
    def open_gripper(self, arm: str) -> None:
        self.arms[arm].set_gripper(0.08)

    def close_gripper(self, arm: str) -> None:
        self.arms[arm].set_gripper(0.004)

    def wait(self, duration_s: float) -> None:
        steps = max(0, int(round(duration_s / float(self.model.opt.timestep))))
        if steps:
            mujoco.mj_step(self.model, self.data, nstep=steps)
            self.mj_step_count += steps
            self._clamp_object_velocities()
            self._check_workpiece_exit()

    def hold(self, duration_s: float) -> None:
        steps = max(0, int(round(duration_s / float(self.model.opt.timestep))))
        self.wait(duration_s)
        self.hold_steps += steps

    def move(
        self,
        arm: str,
        position: tuple[float, float, float],
        *,
        quat: tuple[float, float, float, float] = DOWNWARD_QUAT,
    ) -> Any:
        self._maybe_fire_compound_fault()
        result = self.arms[arm].move_to(position, quat)
        self.mj_step_count += int(getattr(result, "steps", 0))
        self._clamp_object_velocities()
        self._record_contacts()
        self._check_workpiece_exit()
        if self.dual:
            self.min_clearance_m = min(self.min_clearance_m, self.min_arm_capsule_distance())
        return result

    def servo_to(self, arm: str, position: tuple[float, float, float]) -> bool:
        result = self.arms[arm].servo_to(position)
        self.mj_step_count += 4
        self._clamp_object_velocities()
        self._record_contacts()
        self._check_workpiece_exit()
        if self.dual:
            self.min_clearance_m = min(self.min_clearance_m, self.min_arm_capsule_distance())
        return result

    def nearest_object(
        self,
        position: np.ndarray,
        *,
        color: str | None = None,
        max_distance_m: float = 0.09,
    ) -> str | None:
        best: tuple[float, str] | None = None
        for entity_id, spec in zip(
            self.built.object_body_names, self.built.spec.objects, strict=False
        ):
            if color is not None and spec.color != color:
                continue
            distance = float(np.linalg.norm(self.object_position(entity_id) - position))
            if best is None or distance < best[0]:
                best = (distance, entity_id)
        if best is None or best[0] > max_distance_m:
            return None
        return best[1]

    def attach(self, arm: str, entity_id: str) -> bool:
        eq_id = self.built.grasp_eq.get((entity_id, arm))
        if eq_id is None:
            return False
        hand = self.model.body(f"{'' if arm == 'single' else arm + '_'}hand")
        hand_position = np.asarray(self.data.xpos[hand.id], dtype=float)
        hand_rotation = np.asarray(self.data.xmat[hand.id], dtype=float).reshape(3, 3)
        object_position = self.object_position(entity_id)
        object_rotation = np.asarray(self.data.xmat[self.model.body(entity_id).id]).reshape(3, 3)
        relative_position = hand_rotation.T @ (object_position - hand_position)
        hand_quat = np.empty(4)
        object_quat = np.empty(4)
        relative_quat = np.empty(4)
        mujoco.mju_mat2Quat(hand_quat, hand_rotation.reshape(9))
        mujoco.mju_mat2Quat(object_quat, object_rotation.reshape(9))
        mujoco.mju_mulQuat(relative_quat, _quat_inverse(hand_quat), object_quat)
        self.model.eq_data[eq_id, 3:6] = relative_position
        self.model.eq_data[eq_id, 6:10] = relative_quat
        self.data.eq_active[eq_id] = 1
        self._holding[arm] = entity_id
        self._attachment_relpose[(arm, entity_id)] = (relative_position, relative_quat)
        return True

    def detach(self, arm: str) -> None:
        entity_id = self._holding.get(arm)
        if entity_id is None:
            return
        eq_id = self.built.grasp_eq.get((entity_id, arm))
        if eq_id is not None:
            self.data.eq_active[eq_id] = 0
        self._holding[arm] = None

    def grasp_object(self, arm: str, entity_id: str) -> bool:
        self.close_gripper(arm)
        self.wait(0.45)
        position = np.asarray(self.arms[arm].tcp_position())
        if float(np.linalg.norm(self.object_position(entity_id) - position)) > 0.10:
            return False
        attached = self.attach(arm, entity_id)
        self.wait(0.12)
        return attached

    def lift(self, arm: str, height_m: float = 0.12) -> Any:
        current = np.asarray(self.arms[arm].tcp_position())
        return self.move(arm, (float(current[0]), float(current[1]), float(current[2]) + height_m))

    def place_object(
        self,
        arm: str,
        zone_center: tuple[float, float, float],
        *,
        object_center_z: float,
        approach_height_m: float = 0.14,
        retreat_home: bool = True,
    ) -> Any:
        entity_id = self._holding.get(arm)
        if entity_id is None:
            return None
        current_tcp = np.asarray(self.arms[arm].tcp_position())
        object_position = self.object_position(entity_id)
        offset = object_position - current_tcp
        target_object = np.array([zone_center[0], zone_center[1], object_center_z], dtype=float)
        target_tcp = target_object - offset
        above = (
            float(target_tcp[0]),
            float(target_tcp[1]),
            float(target_tcp[2] + approach_height_m),
        )
        self.move(arm, above)
        preplace = (
            float(target_tcp[0]),
            float(target_tcp[1]),
            float(target_tcp[2] + 0.045),
        )
        self.move(arm, preplace)
        self.move(arm, (float(target_tcp[0]), float(target_tcp[1]), float(target_tcp[2])))
        self.detach(arm)
        self.open_gripper(arm)
        self.wait(0.2)
        # 先垂直抬高离开放置面，再回收到桌侧安全位，避免扫落堆叠物。
        self.move(
            arm,
            (float(target_tcp[0]), float(target_tcp[1]), float(target_tcp[2] + 0.20)),
        )
        if retreat_home:
            home = (
                (0.08, -0.18, 0.72)
                if arm == "single"
                else (0.08, -0.60 if arm == "left" else 0.60, 0.72)
            )
            self.move(arm, home)
        self.wait(0.2)
        return target_tcp

    def open_drawer(self, handle_position: tuple[float, float, float]) -> bool:
        if not self.built.drawer_joint:
            return False
        arm = "single"
        target = np.asarray(handle_position, dtype=float)
        self.open_gripper(arm)
        self.move(arm, (float(target[0]), float(target[1]), max(0.13, float(target[2]) + 0.06)))
        self.move(arm, (float(target[0]), float(target[1]), float(target[2])))
        self.close_gripper(arm)
        self.wait(0.2)
        if not self.attach(arm, "drawer"):
            return False
        self.wait(0.1)
        pulled = (float(target[0] - 0.15), float(target[1]), float(target[2]))
        self.move(arm, pulled)
        self.wait(0.2)
        opening = self.drawer_position()
        # 松手后抽屉按 stiffness/damping 缓闭；先解除 weld，再张开手爪。
        self.detach(arm)
        self.open_gripper(arm)
        self.wait(0.1)
        return opening >= 0.12

    def close_drawer(self) -> float:
        if not self.built.drawer_joint:
            return 0.0
        self.detach("single")
        self.open_gripper("single")
        # 高阻尼关节缓闭；留出 30 s 物理时间确保回到 90% 以上闭合度。
        self.wait(15.0)
        address = self.model.jnt_qposadr[self.model.joint(self.built.drawer_joint).id]
        return float(self.data.qpos[address])

    def verify_object_slip(self) -> bool:
        if not self._fault_slip or not self.holding_any:
            return False
        entity_id = self.holding_object
        if entity_id is None:
            return False
        self.detach("single")
        self._fault_slip = False
        return True

    def _clamp_object_velocities(self) -> None:
        """抑制焊接/接触瞬时冲量导致的自由物体数值爆炸。"""
        for dofs in self._object_dofs.values():
            linear = np.asarray(self.data.qvel[dofs[:3]], dtype=float)
            angular = np.asarray(self.data.qvel[dofs[3:]], dtype=float)
            linear_norm = float(np.linalg.norm(linear))
            if linear_norm > 2.5:
                self.data.qvel[dofs[:3]] = linear * (2.5 / linear_norm)
            angular_norm = float(np.linalg.norm(angular))
            if angular_norm > 12.0:
                self.data.qvel[dofs[3:]] = angular * (12.0 / angular_norm)

    def _record_contacts(self) -> None:
        contacts: set[tuple[str, str]] = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first = self.model.geom(int(contact.geom1)).name
            second = self.model.geom(int(contact.geom2)).name
            if "finger" in first or "finger" in second:
                contacts.add((first, second))

            def is_arm_geom(name: str, side: str) -> bool:
                return name.startswith(f"{side}_") and any(
                    token in name for token in ("link", "hand", "finger")
                )

            left_right = (is_arm_geom(first, "left") and is_arm_geom(second, "right")) or (
                is_arm_geom(second, "left") and is_arm_geom(first, "right")
            )
            if left_right:
                self._arm_collision_events.append({"geoms": [first, second]})
        for pair in contacts - self._last_step_contacts:
            self._collision_events.append({"geoms": list(pair)})
        self._last_step_contacts = contacts

    def _maybe_fire_compound_fault(self) -> None:
        if not self._compound_fault_pending or self._compound_fault_fired:
            return
        if self.holding_object == "part_b":
            self._compound_fault_pending = False
            self._compound_fault_fired = True
            self._fault_slip = True
            for arm, held in tuple(self._holding.items()):
                if held == "part_b":
                    self.detach(arm)
                    self.open_gripper(arm)
            self.wait(0.15)
            self._depth_noise_m = max(self._depth_noise_m, 0.003)
            self._depth_dropout = max(self._depth_dropout, 0.05)

    def set_platform_speed(self, speed_m_s: float) -> None:
        if self.built.platform_joint is None:
            return
        self.data.ctrl[self.model.actuator("platform_act").id] = float(speed_m_s)

    def platform_position(self) -> float:
        if self.built.platform_joint is None:
            return 0.0
        address = self.model.jnt_qposadr[self.model.joint(self.built.platform_joint).id]
        return float(self.data.qpos[address])

    def drawer_position(self) -> float:
        if self.built.drawer_joint is None:
            return 0.0
        address = self.model.jnt_qposadr[self.model.joint(self.built.drawer_joint).id]
        return float(self.data.qpos[address])

    def lid_position(self) -> float:
        if self.built.lid_joint is None:
            return 0.0
        address = self.model.jnt_qposadr[self.model.joint(self.built.lid_joint).id]
        return float(self.data.qpos[address])

    def object_displacement(self, entity_id: str) -> float:
        return float(
            np.linalg.norm(
                self.object_position(entity_id) - self._initial_object_positions[entity_id]
            )
        )

    def object_tilt_deg(self, entity_id: str) -> float:
        quat = self.object_quat(entity_id)
        inverse = _quat_inverse(self._initial_object_quats[entity_id])
        relative = np.empty(4)
        mujoco.mju_mulQuat(relative, quat, inverse)
        if relative[0] < 0:
            relative *= -1.0
        sine = float(np.linalg.norm(relative[1:]))
        if sine < 1e-9:
            return 0.0
        return float(np.degrees(2.0 * math.atan2(sine, float(relative[0]))))

    def zone_center(self, zone_id: str) -> tuple[float, float, float] | None:
        for zone in self.built.spec.zones:
            if zone.zone_id == zone_id:
                return zone.center_m
        return None

    def object_in_zone(self, entity_id: str, zone_id: str, *, tolerance_m: float = 0.035) -> bool:
        center = self.zone_center(zone_id)
        if center is None:
            return False
        position = self.object_position(entity_id)
        return bool(
            abs(position[0] - center[0]) <= tolerance_m
            and abs(position[1] - center[1]) <= tolerance_m
        )

    def close(self) -> None:
        self._renderer.close()
