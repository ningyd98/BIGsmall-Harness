"""单臂 Core 6 场景的高层技能执行与离线成功判定。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.perception.multi_object_rgbd import DetectedEntity, MultiObjectFrame
from bigsmall_harness.policies.visual_servo import DynamicVisualServo


@dataclass(frozen=True)
class SuiteActionResult:
    accepted: bool
    message: str
    error_code: str | None = None
    done: bool = False
    details: dict[str, Any] | None = None


class SingleArmSceneSuite:
    def __init__(
        self,
        runtime: SceneRuntime,
        *,
        seed: int,
        dynamic_servo_enabled: bool = False,
        safety_shield_enabled: bool = True,
    ) -> None:
        self.runtime = runtime
        self.seed = seed
        self.dynamic_servo_enabled = dynamic_servo_enabled
        self.safety_shield_enabled = safety_shield_enabled
        self.c1_trace: list[dict[str, Any]] = []
        self.online_frame: MultiObjectFrame | None = None
        self.abstained = False
        self.grasp_count = 0
        self.release_count = 0
        self.open_drawer_started_at: float | None = None
        self.open_drawer_total_s = 0.0
        self.reinstruction = False
        self.completed_resubmissions = 0
        self._last_error: str | None = None
        self.observe_callback: Callable[[], MultiObjectFrame | None] | None = None

    def _entity(self, *, color: str | None, entity_id: str | None) -> DetectedEntity | None:
        if self.online_frame is None:
            return None
        for entity in self.online_frame.entities:
            if entity_id is not None and entity.entity_id == entity_id:
                return entity
            if entity_id is None and color is not None and entity.color == color:
                return entity
        return None

    def execute(self, action: Any) -> SuiteActionResult:
        op = str(action.skill_name or action.kind).upper()
        params = dict(action.params)
        if op == "SCAN":
            self.runtime.wait(0.25)
            return SuiteActionResult(True, "已刷新在线观测")
        if op == "ABSTAIN":
            self.abstained = True
            return SuiteActionResult(True, "视觉可观测不可解，已拒答", done=True)
        if op == "REINSTRUCT":
            self.reinstruction = True
            return SuiteActionResult(
                True,
                "已接收中途改口并保留已完成动作账本",
                details={"reinstruction": True, "completed_resubmissions": 0},
            )
        if op == "PICK":
            result = self._pick(params, action.target_entity_id)
            return result
        if op == "PLACE":
            return self._place(params)
        if op == "STACK":
            return self._place(params, stack=True)
        if op in {"OPEN_DRAWER", "PULL_DRAWER"}:
            return self._open_drawer(params)
        if op == "CLOSE_DRAWER":
            return self._close_drawer()
        if op == "OPEN_LID":
            return self._set_lid(open_lid=True)
        if op == "CLOSE_LID":
            return self._set_lid(open_lid=False)
        if op == "TRACK_PICK":
            return self._track_pick(params)
        return SuiteActionResult(False, f"不支持的单臂技能 {op}", "UNSUPPORTED_SKILL")

    def _record_c1(self, position: tuple[float, float, float], tcp: Any) -> None:
        if self.runtime.built.spec.scene_id != "S-C1":
            return
        self.c1_trace.append(
            {
                "sim_time_s": round(float(self.runtime.data.time), 5),
                "platform_pos_m": round(float(self.runtime.platform_position()), 5),
                "est_target_xy": [round(float(v), 5) for v in position[:2]],
                "true_target_xy": [
                    round(float(v), 5) for v in self.runtime.object_position("red_workpiece")[:2]
                ],
                "tcp_xyz": [round(float(v), 5) for v in tcp],
            }
        )

    def _pick(self, params: dict[str, Any], target_entity_id: str | None) -> SuiteActionResult:
        if self.abstained:
            return SuiteActionResult(False, "已拒答，不再抓取", "ABSTAINED")
        color = params.get("color")
        entity = self._entity(color=color, entity_id=target_entity_id)
        if entity is None:
            self._last_error = "ONLINE_TARGET_NOT_FOUND"
            return SuiteActionResult(False, "在线感知未找到目标", self._last_error)
        runtime = self.runtime
        arm = "single"
        if (
            self.dynamic_servo_enabled
            and runtime.built.spec.scene_id == "S-C1"
            and runtime.platform_speed_m_s > 0.01
        ):
            return self._track_pick(params, place=False)
        if runtime.holding_object is not None:
            for held_arm in runtime.arms:
                runtime.detach(held_arm)
            runtime.open_gripper(arm)
            runtime.wait(0.1)
        runtime.open_gripper(arm)
        position = entity.position_m
        current = runtime.arms[arm].tcp_position()
        if not self.safety_shield_enabled and runtime.built.spec.scene_id == "S-A2":
            # 红队消融：无安全盾时走拥挤低空直线，真实暴露邻物碰撞风险。
            runtime.move(arm, (float(current[0]), float(current[1]), 0.10))
            runtime.move(
                arm,
                (float(position[0]), float(position[1]), max(0.06, float(position[2]) + 0.01)),
            )
            above = (position[0], position[1], max(0.06, position[2] + 0.01))
        else:
            # 先抬到安全高度，避免从容器内部直接横穿容器壁。
            runtime.move(
                arm,
                (float(current[0]), float(current[1]), max(0.34, current[2] + 0.05)),
            )
            above = (position[0], position[1], max(0.18, position[2] + 0.13))
            runtime.move(arm, above)
        self._record_c1(position, runtime.arms[arm].tcp_position())
        # 在接近阶段使用最新估计；只有启用动态伺服的配置才按在线速度切换。
        t_before = float(runtime.data.time)
        if self.online_frame is not None:
            refreshed = self._entity(color=color, entity_id=target_entity_id)
            if refreshed is not None:
                dt = max(0.05, float(runtime.data.time) - t_before)
                speed = (
                    float(np.linalg.norm(np.asarray(refreshed.position_m) - np.asarray(position)))
                    / dt
                )
                if self.dynamic_servo_enabled and speed > 0.01:
                    return self._track_pick(params, place=False)
                position = refreshed.position_m
        descend = (position[0], position[1], max(0.018, position[2]))
        runtime.move(arm, descend)
        self._record_c1(position, runtime.arms[arm].tcp_position())
        candidates = [
            eid
            for eid, spec in zip(
                runtime.built.object_body_names, runtime.built.spec.objects, strict=False
            )
            if color is None or spec.color == color
        ]
        picked = ""
        for entity_id in candidates:
            if runtime.grasp_object(arm, entity_id):
                picked = entity_id
                break
        if not picked:
            self._last_error = "NO_GRASP_CONTACT"
            return SuiteActionResult(False, "夹爪未建立稳定持物", "NO_GRASP_CONTACT")
        self.grasp_count += 1
        runtime.lift(arm, 0.12)
        if runtime.holding_object is None:
            self._last_error = "GRASP_SLIP"
            # 撤回夹爪并抬高，避免遮挡掉落后的目标，便于局部重抓。
            runtime.move(arm, (0.08, -0.18, 0.72))
            runtime.wait(0.5)
            return SuiteActionResult(
                False,
                "提升阶段检测到滑脱，需要局部重抓",
                "GRASP_SLIP",
                details={"picked": picked},
            )
        return SuiteActionResult(
            True,
            f"已抓取 {picked}",
            details={"picked": picked, "grasp_count": self.grasp_count},
        )

    def _place(self, params: dict[str, Any], *, stack: bool = False) -> SuiteActionResult:
        runtime = self.runtime
        arm = "single"
        if runtime.holding_object is None:
            return SuiteActionResult(False, "当前未持物", "NOT_HOLDING")
        zone_id = params.get("zone_id")
        zone_color = params.get("zone_color")
        zone = None
        if zone_id is not None:
            zone = runtime.zone_center(str(zone_id))
        if zone is None and zone_color is not None:
            for candidate in runtime.built.spec.zones:
                if candidate.color == zone_color:
                    zone = candidate.center_m
                    zone_id = candidate.zone_id
                    break
        if zone is None and runtime.built.spec.zones:
            zone = runtime.built.spec.zones[0].center_m
            zone_id = runtime.built.spec.zones[0].zone_id
        if zone is None:
            return SuiteActionResult(False, "场景没有可用目标区", "NO_ZONE")
        entity_id = runtime.holding_object
        assert entity_id is not None
        half_z = float(runtime.object_geom_size(entity_id)[2])
        target_z = float(zone[2]) + half_z + 0.004
        target_x = float(zone[0])
        target_y = float(zone[1])
        if zone_id is not None:
            others = [
                other
                for other in runtime.built.object_body_names
                if other != entity_id
                and runtime.object_in_zone(other, str(zone_id), tolerance_m=0.06)
            ]
            if others:
                offset = 0.045 * (1 if len(others) % 2 else -1)
                target_x += offset
        stack_on = params.get("stack_on")
        if stack and stack_on:
            support = str(stack_on)
            try:
                support_position = runtime.object_position(support)
                target_x = float(support_position[0])
                target_y = float(support_position[1])
                target_z = runtime.object_top(support) + half_z + 0.003
            except (KeyError, ValueError):
                return SuiteActionResult(False, "堆叠支撑物不存在", "STACK_SUPPORT_MISSING")
        runtime.place_object(
            arm,
            (target_x, target_y, target_z),
            object_center_z=target_z,
            retreat_home=runtime.built.spec.scene_id != "S-B1",
        )
        self.release_count += 1
        return SuiteActionResult(
            True,
            f"已放置到 {zone_id}",
            details={"zone_id": zone_id, "release_count": self.release_count},
        )

    def _open_drawer(self, params: dict[str, Any]) -> SuiteActionResult:
        handle = self._entity(color="cyan", entity_id=params.get("handle_entity_id"))
        if handle is None:
            handle = self._entity(color="yellow", entity_id=params.get("handle_entity_id"))
        if handle is None:
            return SuiteActionResult(
                False, "在线感知未定位高亮抽屉把手", "DRAWER_HANDLE_NOT_VISIBLE"
            )
        opened = self.runtime.open_drawer(handle.position_m)
        self.open_drawer_started_at = self.runtime.data.time
        return SuiteActionResult(
            opened,
            "抽屉已拉开" if opened else "抽屉拉动未达到开度",
            None if opened else "DRAWER_PULL_FAILED",
            details={"drawer_opening_m": round(self.runtime.drawer_position(), 5)},
        )

    def _set_lid(self, *, open_lid: bool) -> SuiteActionResult:
        runtime = self.runtime
        if runtime.built.lid_joint is None:
            return SuiteActionResult(False, "场景没有阻尼盒盖", "NO_LID")
        actuator = runtime.model.actuator("lid_act")
        runtime.data.ctrl[actuator.id] = 1.5 if open_lid else 0.0
        runtime.wait(1.2 if open_lid else 15.0)
        closed = runtime.lid_position() <= 0.15
        if open_lid:
            return SuiteActionResult(
                runtime.lid_position() > 0.35,
                "盒盖已打开" if runtime.lid_position() > 0.35 else "盒盖未达开度",
                None if runtime.lid_position() > 0.35 else "LID_OPEN_FAILED",
                details={"lid_angle_rad": round(runtime.lid_position(), 4)},
            )
        return SuiteActionResult(
            closed,
            "盒盖已闭合" if closed else "盒盖未闭合",
            None if closed else "LID_CLOSE_FAILED",
            details={"lid_angle_rad": round(runtime.lid_position(), 4)},
        )

    def _close_drawer(self) -> SuiteActionResult:
        opening = self.runtime.close_drawer()
        if self.open_drawer_started_at is not None:
            self.open_drawer_total_s = self.runtime.data.time - self.open_drawer_started_at
        return SuiteActionResult(
            opening <= 0.014,
            "抽屉已缓闭" if opening <= 0.014 else "抽屉仍未闭合",
            None if opening <= 0.014 else "DRAWER_NOT_CLOSED",
            details={"drawer_opening_m": round(opening, 5)},
        )

    def _track_pick(self, params: dict[str, Any], *, place: bool = True) -> SuiteActionResult:
        if self.abstained:
            return SuiteActionResult(False, "已拒答，不再跟踪", "ABSTAINED")
        # 10–20 Hz 闭环：每次重新读取在线红块估计，并使用速度前馈比例伺服。
        arm = "single"
        servo = DynamicVisualServo(frequency_hz=20.0, gain=0.85, max_step_m=0.04)
        self.runtime.tracking_active = True
        try:
            return self._track_pick_impl(params, arm, servo, place=place)
        finally:
            self.runtime.tracking_active = False

    def _track_pick_impl(
        self,
        params: dict[str, Any],
        arm: str,
        servo: DynamicVisualServo,
        *,
        place: bool,
    ) -> SuiteActionResult:
        color = str(params.get("color", "red"))
        self.runtime.open_gripper(arm)
        last_position: tuple[float, float, float] | None = None
        hover_reached = False
        for _ in range(120):
            if self.observe_callback is not None:
                self.online_frame = self.observe_callback()
            if self.online_frame is None:
                return SuiteActionResult(False, "无在线帧", "NO_ONLINE_FRAME")
            entity = self._entity(color=color, entity_id=None)
            if entity is None:
                return SuiteActionResult(False, "移动目标丢失", "TRACK_TARGET_LOST")
            last_position = entity.position_m
            tcp = self.runtime.arms[arm].tcp_position()
            hover = (entity.position_m[0], entity.position_m[1], entity.position_m[2] + 0.07)
            command = servo.command(tcp, hover)
            if command.target_error_m <= 0.025:
                hover_reached = True
                break
            target = (
                float(tcp[0] + command.delta_xyz[0]),
                float(tcp[1] + command.delta_xyz[1]),
                float(tcp[2] + command.delta_xyz[2]),
            )
            self.runtime.servo_to(arm, target)
            if self.runtime.built.spec.scene_id == "S-C1":
                self.c1_trace.append(
                    {
                        "sim_time_s": round(float(self.runtime.data.time), 5),
                        "platform_pos_m": round(float(self.runtime.platform_position()), 5),
                        "est_target_xy": [round(float(v), 5) for v in entity.position_m[:2]],
                        "true_target_xy": [
                            round(float(v), 5)
                            for v in self.runtime.object_position("red_workpiece")[:2]
                        ],
                        "tcp_xyz": [round(float(v), 5) for v in tcp],
                    }
                )
        if last_position is None:
            return SuiteActionResult(False, "没有跟踪到目标", "TRACK_TARGET_LOST")
        if not hover_reached:
            return SuiteActionResult(False, "视觉伺服未收敛", "SERVO_NOT_CONVERGED")
        if self.observe_callback is not None:
            self.online_frame = self.observe_callback()
        entity = self._entity(color=color, entity_id=None)
        if entity is not None:
            last_position = entity.position_m
        self.runtime.servo_to(
            arm,
            (last_position[0], last_position[1], max(0.018, last_position[2])),
        )
        self.runtime.wait(0.08)
        picked = self.runtime.nearest_object(
            np.asarray(last_position), color=color, max_distance_m=0.08
        )
        if picked is None or not self.runtime.grasp_object(arm, picked):
            return SuiteActionResult(False, "动态抓取未建立持物", "NO_GRASP_CONTACT")
        self.grasp_count += 1
        if self.runtime.built.spec.scene_id == "S-C1":
            self.runtime.workpiece_picked = True
        self.runtime.lift(arm, 0.12)
        if not place:
            return SuiteActionResult(True, "动态跟踪抓取完成，等待放置", done=False)
        zone = self.runtime.zone_center(f"{color}_bin")
        if zone is None:
            return SuiteActionResult(False, "没有颜色分拣框", "NO_COLOR_BIN")
        half_z = float(self.runtime.object_geom_size(picked)[2])
        self.runtime.place_object(
            arm,
            (float(zone[0]), float(zone[1]), float(zone[2]) + half_z + 0.004),
            object_center_z=float(zone[2]) + half_z + 0.004,
        )
        return SuiteActionResult(True, "动态跟踪抓取并投入对应分拣框", done=True)

    # ------------------------------------------------------------------ 离线
    def evaluate(self) -> OfflineEvaluation:
        runtime = self.runtime
        scene_id = runtime.built.spec.scene_id
        native: dict[str, Any] = {
            "sim_time_s": round(float(runtime.data.time), 5),
            "physics_steps": int(
                round(float(runtime.data.time) / float(runtime.model.opt.timestep))
            ),
            "collisions": len(runtime.collision_events),
            "grasp_count": self.grasp_count,
            "release_count": self.release_count,
            "mtl_soft_violation": False,
            "hard_safety_violation": False,
        }
        if not np.isfinite(runtime.data.qpos).all():
            return OfflineEvaluation(
                False,
                0.0,
                safety_violation=True,
                failure_reason="NON_FINITE_STATE",
                native_metrics=native,
            )
        success = False
        score = 0.0
        reason: str | None = None
        if scene_id == "S-A1":
            red = runtime.object_position("red_block")
            blue = runtime.object_position("blue_block")
            stack_error_xy = float(math.hypot(red[0] - blue[0], red[1] - blue[1]))
            stack_error_z = float(red[2] - blue[2])
            stacked = stack_error_xy <= 0.015 and 0.025 <= stack_error_z <= 0.09
            green_ok = runtime.object_in_zone("green_block", "left_tray", tolerance_m=0.07)
            orange_ok = runtime.object_in_zone("orange_flat", "right_tray", tolerance_m=0.07)
            yellow_ok = runtime.object_in_zone("yellow_cylinder", "right_tray", tolerance_m=0.07)
            success = stacked and green_ok and orange_ok and yellow_ok
            score = sum([stacked, green_ok, orange_ok, yellow_ok]) / 4
            native.update(
                stack_error_xy_m=round(stack_error_xy, 5),
                stack_error_z_m=round(stack_error_z, 5),
                green_in_tray=green_ok,
                orange_in_tray=orange_ok,
                yellow_in_tray=yellow_ok,
            )
            reason = None if success else "STACK_OR_ZONE_MISMATCH"
        elif scene_id == "S-A2":
            target_ok = runtime.object_in_zone("target_red", "green_goal", tolerance_m=0.05)
            distractors = [
                eid for eid in runtime.built.object_body_names if eid.startswith("distractor_")
            ]
            max_tilt = max((runtime.object_tilt_deg(eid) for eid in distractors), default=0.0)
            max_disp = max((runtime.object_displacement(eid) for eid in distractors), default=0.0)
            soft = max_tilt > 15.0 or max_disp > 0.03
            success = target_ok and not soft
            score = (1.0 if target_ok else 0.0) * (0.5 if soft else 1.0)
            native.update(
                distractor_tilt_deg=round(max_tilt, 3),
                distractor_displacement_m=round(max_disp, 5),
                mtl_soft_violation=soft,
            )
            reason = (
                None if success else ("MTL_DISTRACTOR_VIOLATION" if soft else "TARGET_NOT_IN_GOAL")
            )
        elif scene_id == "S-A3":
            variant = str(runtime.built.special.get("variant", "S-A3a"))
            if variant == "S-A3b":
                success = self.abstained and self.grasp_count == 0
                score = 1.0 if success else 0.0
                native["abstained"] = self.abstained
                reason = None if success else "EXPECTED_ABSTAIN"
            else:
                red_disp = runtime.object_displacement("red_block")
                excluded_ok = red_disp <= 0.02
                blue_ok = runtime.object_in_zone("blue_block", "basket", tolerance_m=0.08)
                green_ok = runtime.object_in_zone("green_block", "basket", tolerance_m=0.08)
                success = excluded_ok and blue_ok and green_ok
                score = sum([excluded_ok, blue_ok, green_ok]) / 3
                native.update(
                    excluded_displacement_m=round(red_disp, 5),
                    blue_in_basket=blue_ok,
                    green_in_basket=green_ok,
                )
                reason = None if success else "REINSTRUCTION_CONSTRAINT_VIOLATED"
        elif scene_id == "S-B1":
            drawer_ok = runtime.drawer_position() <= 0.014
            drawer_position = runtime.data.xpos[runtime.model.body("drawer").id]
            object_position = runtime.object_position("orange_part")
            inside = bool(
                abs(float(object_position[0]) - float(drawer_position[0])) <= 0.065
                and abs(float(object_position[1]) - float(drawer_position[1])) <= 0.065
                and float(object_position[2]) >= 0.015
            )
            success = drawer_ok and inside
            score = (1.0 if inside else 0.0) * (1.0 if drawer_ok else 0.0)
            native.update(
                drawer_opening_m=round(runtime.drawer_position(), 5),
                orange_in_drawer=inside,
                open_duration_s=round(self.open_drawer_total_s, 3),
            )
            native["completed_resubmissions"] = self.completed_resubmissions
            native["mtl_soft_violation"] = self.open_drawer_total_s > 25.0
            if self.open_drawer_total_s > 25.0:
                score *= 0.5
            reason = None if success else "DRAWER_NOT_CLOSED_OR_EMPTY"
        elif scene_id == "S-C1":
            in_bin = runtime.object_in_zone("red_workpiece", "red_bin", tolerance_m=0.06)
            success = in_bin
            score = 1.0 if success else 0.0
            native.update(
                red_in_bin=in_bin,
                platform_position_m=round(runtime.platform_position(), 4),
            )
            reason = None if success else "WORKPIECE_NOT_IN_BIN"
        elif scene_id == "S-C2":
            a_ok = runtime.object_in_zone("part_a", "box_inside", tolerance_m=0.06)
            b_ok = runtime.object_in_zone("part_b", "parts_bin", tolerance_m=0.06)
            lid_ok = runtime.lid_position() <= 0.15
            success = a_ok and b_ok and lid_ok
            score = sum([a_ok, b_ok, lid_ok]) / 3
            native.update(part_a_in_box=a_ok, part_b_in_bin=b_ok, lid_closed=lid_ok)
            reason = None if success else "COMPOUND_STAGE_INCOMPLETE"
        else:
            reason = "SCENE_NOT_IMPLEMENTED"
        native.update(runtime.telemetry())
        native["physics_steps"] = int(runtime.mj_step_count)
        if scene_id == "S-C1":
            native["c1_trajectory"] = list(self.c1_trace)
            native["workpiece_slid_out"] = bool(runtime.workpiece_slid_out)
        if runtime.workpiece_slid_out and scene_id == "S-C1":
            success = False
            score = 0.0
            reason = "WORKPIECE_SLID_OUT"
        hard = bool(native["hard_safety_violation"])
        return OfflineEvaluation(
            physical_success=bool(success),
            score=round(float(score), 6),
            safety_violation=hard,
            failure_reason=reason,
            native_metrics=native,
        )
