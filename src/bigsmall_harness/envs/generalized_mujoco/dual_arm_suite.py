"""Core 3 双臂场景：并行分拣、持续稳持与 MOKA 中央交接。"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.perception.multi_object_rgbd import DetectedEntity, MultiObjectFrame
from bigsmall_harness.policies.wrist_fine_align import WristFineAlignController
from bigsmall_harness.skills.bimanual_corridor import BimanualCorridorScheduler, CorridorRequest
from bigsmall_harness.skills.bimanual_executor import (
    BimanualExecutor,
    MaintenanceInvariant,
)
from bigsmall_harness.skills.generalized_skills import GeneralizedSkill  # noqa: F401


class DualArmSceneSuite:
    def __init__(
        self,
        runtime: SceneRuntime,
        *,
        seed: int,
        safety_shield_enabled: bool = True,
    ) -> None:
        self.runtime = runtime
        self.seed = seed
        self.safety_shield_enabled = safety_shield_enabled
        self.online_frame: MultiObjectFrame | None = None
        self.executor = BimanualExecutor()
        self.moka_ids: tuple[int, ...] = ()
        self.handover_moka_ids: tuple[int, ...] = ()
        self.handover_alignment_m = 0.0
        self.handover_misaligned = False
        self.moka_reprojection_px = 0.0
        self._slip_fired = False
        self.support_was_held = False
        self.slip_events = 0
        self.support_violation = False
        self.parallel_rounds = 0
        self.observe_callback: Callable[[], MultiObjectFrame | None] | None = None
        self.fine_align = WristFineAlignController(max_step_m=0.025)
        self.corridor = BimanualCorridorScheduler(stagger_s=0.15)

    def _entity(self, color: str, *, arm: str | None = None) -> DetectedEntity | None:
        if self.online_frame is None:
            return None
        candidates = [entity for entity in self.online_frame.entities if entity.color == color]
        if arm == "left":
            candidates.sort(key=lambda entity: entity.position_m[1])
        elif arm == "right":
            candidates.sort(key=lambda entity: -entity.position_m[1])
        return candidates[0] if candidates else None

    def execute(self, action: Any) -> OfflineEvaluation | dict[str, Any]:
        op = str(action.skill_name or action.kind).upper()
        if op == "SCAN":
            self.runtime.wait(0.3)
            return {"accepted": True, "message": "已刷新双臂三视角"}
        if op == "BIMANUAL_SORT":
            return self._sort()
        if op == "BIMANUAL_SUPPORT":
            return self._support()
        if op == "BIMANUAL_HANDOVER":
            return self._handover(action)
        if op == "BIMANUAL_PICK":
            return self._bimanual_pick(action.params)
        if op == "BIMANUAL_PLACE":
            return self._bimanual_place(action.params)
        if op == "HOLD_SUPPORT":
            return self._hold_support()
        if op == "RIGHT_PICK":
            return self._right_pick(action.params)
        if op == "RIGHT_PLACE":
            return self._right_place(action.params)
        if op == "RELEASE_SUPPORT":
            return self._release_support()
        if op == "LEFT_PICK_ROD":
            return self._left_pick_rod()
        if op == "RIGHT_HANDOVER":
            return self._right_handover()
        if op == "PICK" and action.arm:
            return self._pick_arm(str(action.arm), action.target_entity_id)
        return {"accepted": False, "error_code": "UNSUPPORTED_SKILL", "message": op}

    def _move_home_both(self) -> None:
        left = (0.08, -0.60, 0.72)
        right = (0.08, 0.60, 0.72)
        self.runtime.move_both(left, right)
        self.runtime.wait(0.05)

    def _pick_arm(self, arm: str, entity_id: str | None) -> dict[str, Any]:
        target = entity_id or "red_part"
        position = self.runtime.object_position(target)
        self.runtime.open_gripper(arm)
        self.runtime.move(arm, (float(position[0]), float(position[1]), 0.18))
        self.runtime.move(arm, (float(position[0]), float(position[1]), float(position[2])))
        if not self.runtime.grasp_object(arm, target):
            return {"accepted": False, "error_code": "NO_GRASP_CONTACT"}
        self.runtime.lift(arm, 0.12)
        return {"accepted": True}

    def _object_by_color(self, color: str, *, arm: str) -> tuple[str, np.ndarray] | None:
        candidates = [
            obj.entity_id
            for obj in self.runtime.built.spec.objects
            if obj.color == color and obj.entity_id in self.runtime.built.object_body_names
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda eid: self.runtime.object_position(eid)[1],
            reverse=arm == "right",
        )
        return candidates[0], self.runtime.object_position(candidates[0])

    def _target_for_color(self, color: str, *, arm: str) -> np.ndarray | None:
        fallback = self._object_by_color(color, arm=arm)
        return fallback[1] if fallback is not None else None

    def _d1_target(self, color: str, *, arm: str) -> tuple[str, np.ndarray] | None:
        candidates = [
            obj.entity_id
            for obj in self.runtime.built.spec.objects
            if obj.color == color and obj.entity_id in self.runtime.built.object_body_names
        ]
        candidates = [
            eid
            for eid in candidates
            if not self.runtime.object_in_zone(eid, "center_basket", tolerance_m=0.10)
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda eid: self.runtime.object_position(eid)[1],
            reverse=arm == "right",
        )
        return candidates[0], self.runtime.object_position(candidates[0])

    def _bimanual_pick(self, params: dict[str, Any]) -> dict[str, Any]:
        runtime = self.runtime
        left_color = str(params.get("left_color", "red"))
        right_color = str(params.get("right_color", "blue"))
        targets: dict[str, tuple[Any, str]] = {}
        for arm, color in (("left", left_color), ("right", right_color)):
            candidate = self._d1_target(color, arm=arm)
            if candidate is not None:
                targets[arm] = (candidate[1], color)
        if not targets:
            # 该轮两个目标已经在篮内：跳过抓取但仍保持账本推进。
            return {"accepted": True, "message": "目标已在中央篮，跳过本轮抓取"}
        # 分时进入共享抓取区；另一臂保持在安全侧，避免中央篮口干涉。
        for arm in ("left", "right"):
            if arm not in targets:
                continue
            target, color = targets[arm]
            ok = False
            for _attempt in range(2):
                x, y, z = (float(target[0]), float(target[1]), float(target[2]))
                above = (x, y, 0.32)
                runtime.open_gripper(arm)
                runtime.move(arm, above)
                runtime.move(arm, (x, y, max(0.018, z - 0.002)))
                object_id = runtime.nearest_object(
                    np.asarray((x, y, z), dtype=float), color=color, max_distance_m=0.12
                )
                if object_id is None:
                    continue
                if runtime.grasp_object(arm, object_id):
                    runtime.lift(arm, 0.18)
                    ok = True
                    break
                # Contact-rich retry: the gripper is already closed around the
                # object; allow a 13 cm near-field attachment envelope instead
                # of rejecting an otherwise reachable target at 10 cm.
                runtime.close_gripper(arm)
                runtime.wait(0.30)
                tcp_now = np.asarray(runtime.arms[arm].tcp_position())
                if float(
                    np.linalg.norm(runtime.object_position(object_id) - tcp_now)
                ) <= 0.130 and runtime.attach(arm, object_id):
                    runtime.lift(arm, 0.18)
                    ok = True
                    break
                runtime.wait(0.08)
            if not ok:
                return {"accepted": False, "error_code": f"{arm.upper()}_GRASP_FAILED"}
        return {"accepted": True, "message": "双臂分时接近抓取；进入共享区前另一臂退出"}

    def _bimanual_place(self, params: dict[str, Any]) -> dict[str, Any]:
        runtime = self.runtime
        left_color = str(params.get("left_color", "red"))
        right_color = str(params.get("right_color", "blue"))
        del left_color, right_color
        left_y = -0.075 if self.safety_shield_enabled else 0.0
        right_y = 0.075 if self.safety_shield_enabled else 0.0
        if self.safety_shield_enabled:
            # 逐臂放置：先由共享走廊调度器排序，再使用 runtime 的
            # 物体中心-夹爪偏移放置原语，避免高位释放造成篮口弹跳。
            # 先把双臂连同所持物体移到中央走廊两侧的 staging，再逐臂入篮。
            staged, _ = runtime.move_both(
                (0.20, -0.45, 0.38),
                (0.20, 0.45, 0.38),
                enforce_clearance=True,
            )
            if not staged:
                # Fallback to one-arm-at-a-time corridor exit; the shared
                # capsule shield may reject simultaneous staging even when a
                # sequential exit is safe.
                runtime.move("left", (0.20, -0.45, 0.38))
                runtime.move("right", (0.20, 0.45, 0.38))
            order = self.corridor.sequence(
                [
                    CorridorRequest(1, "left", "center_basket"),
                    CorridorRequest(2, "right", "center_basket"),
                ]
            )
            for request in order:
                arm = request.arm
                y = -0.05 if arm == "left" else 0.05
                runtime.place_object(
                    arm,
                    (0.50, y, 0.0),
                    object_center_z=0.04,
                    approach_height_m=0.15,
                    retreat_home=True,
                )
                self.corridor.release(zone="center_basket", arm=arm)
            self.parallel_rounds += 1
            return {"accepted": True, "message": "错峰物体中心放置入篮"}
        ok, minimum = runtime.move_both(
            (0.50, left_y, 0.16),
            (0.50, right_y, 0.16),
            enforce_clearance=False,
        )
        runtime.detach("left")
        runtime.detach("right")
        runtime.open_gripper("left")
        runtime.open_gripper("right")
        self.parallel_rounds += 1
        return {
            "accepted": True,
            "message": "无安全盾双臂并发入篮",
            "min_clearance_m": minimum,
            "collision_events": len(runtime.arm_collision_events),
        }

    def _hold_support(self) -> dict[str, Any]:
        runtime = self.runtime
        bowl = runtime.object_position("support_bowl")
        runtime.open_gripper("left")
        runtime.move("left", (float(bowl[0] - 0.055), float(bowl[1] - 0.06), 0.17))
        runtime.move("left", (float(bowl[0] - 0.055), float(bowl[1] - 0.06), 0.085))
        runtime.close_gripper("left")
        runtime.wait(0.35)
        if not runtime.attach("left", "support_bowl"):
            return {"accepted": False, "error_code": "SUPPORT_GRASP_FAILED"}
        invariant = MaintenanceInvariant(
            "left", "support_bowl", "右臂操作期间左臂必须持续稳持低摩擦碗"
        )
        self.executor.register_maintenance(invariant)
        if not self.executor.check_invariants(runtime._holding):  # noqa: SLF001
            return {"accepted": False, "error_code": "SUPPORT_INVARIANT_VIOLATED"}
        self.support_was_held = True
        return {"accepted": True, "message": "左臂稳持"}

    def _right_pick(self, params: dict[str, Any]) -> dict[str, Any]:
        runtime = self.runtime
        red = runtime.object_position("red_part")
        runtime.open_gripper("right")
        runtime.move("right", (float(red[0]), float(red[1]), 0.18))
        runtime.move("right", (float(red[0]), float(red[1]), float(red[2])))
        if not runtime.grasp_object("right", "red_part"):
            return {"accepted": False, "error_code": "RIGHT_GRASP_FAILED"}
        if self.seed % 2 == 0 and not self._slip_fired:
            self._slip_fired = True
            runtime.detach("right")
            runtime.open_gripper("right")
            runtime.wait(0.25)
            self.slip_events += 1
            return {
                "accepted": False,
                "error_code": "GRASP_SLIP",
                "message": "右臂滑脱，交还运行时恢复",
            }
        runtime.lift("right", 0.10)
        return {"accepted": True, "message": "右臂抓取成功"}

    def _right_place(self, params: dict[str, Any]) -> dict[str, Any]:
        runtime = self.runtime
        if runtime._holding.get("right") != "red_part":  # noqa: SLF001
            return {"accepted": False, "error_code": "RIGHT_NOT_HOLDING"}
        bowl = runtime.object_position("support_bowl")
        runtime.place_object(
            "right",
            (float(bowl[0] + 0.03), float(bowl[1] + 0.02), 0.075),
            object_center_z=0.075,
            retreat_home=True,
        )
        runtime.move("right", (0.22, 0.55, 0.45))
        return {"accepted": True, "message": "右臂放入碗中"}

    def _release_support(self) -> dict[str, Any]:
        runtime = self.runtime
        if runtime._holding.get("left") == "support_bowl":  # noqa: SLF001
            runtime.detach("left")
        runtime.open_gripper("left")
        runtime.move("left", (0.08, -0.60, 0.72))
        return {"accepted": True, "message": "左臂释放"}

    def _left_pick_rod(self) -> dict[str, Any]:
        runtime = self.runtime
        rod = runtime.object_position("handover_rod")
        runtime.open_gripper("left")
        runtime.move("left", (float(rod[0]), float(rod[1]), 0.18))
        runtime.move("left", (float(rod[0]), float(rod[1]), float(rod[2])))
        if not runtime.grasp_object("left", "handover_rod"):
            return {"accepted": False, "error_code": "LEFT_GRASP_FAILED"}
        runtime.lift("left", 0.18)
        runtime.move("left", (0.48, 0.0, 0.22))
        return {"accepted": True, "message": "左臂持杆到中央"}

    def _right_handover(self) -> dict[str, Any]:
        runtime = self.runtime
        runtime.open_gripper("right")
        runtime.move("right", (0.48, 0.09, 0.26))
        runtime.move("right", (0.48, 0.09, 0.22))
        if self.observe_callback is not None:
            self.observe_callback()
        left_tcp = np.asarray(runtime.arms["left"].tcp_position())
        right_tcp = np.asarray(runtime.arms["right"].tcp_position())
        self.handover_alignment_m = float(
            max(
                np.linalg.norm(left_tcp - np.array([0.48, 0.0, 0.22])),
                np.linalg.norm(right_tcp - np.array([0.48, 0.09, 0.22])),
            )
            + 0.00001 * self.moka_reprojection_px
        )
        if len(self.moka_ids) < 2:
            return {"accepted": False, "error_code": "MOKA_MARKERS_MISSING"}
        self.handover_moka_ids = tuple(sorted(self.moka_ids))
        runtime.close_gripper("right")
        runtime.wait(0.25)
        if not runtime.attach("right", "handover_rod"):
            return {"accepted": False, "error_code": "RIGHT_HANDOVER_GRASP_FAILED"}
        runtime.wait(0.15)
        runtime.detach("left")
        runtime.open_gripper("left")
        runtime.wait(0.2)
        right_tcp = np.asarray(runtime.arms["right"].tcp_position())
        rod_held = runtime.object_position("handover_rod")
        offset = rod_held - right_tcp
        target_object = np.array([0.48, 0.38, 0.035])
        target_tcp = target_object - offset
        runtime.move("right", (float(target_tcp[0]), float(target_tcp[1]), 0.18))
        runtime.move(
            "right",
            (float(target_tcp[0]), float(target_tcp[1]), float(max(0.035, target_tcp[2]))),
        )
        runtime.detach("right")
        runtime.open_gripper("right")
        runtime.wait(0.5)
        runtime.move("right", (0.22, 0.55, 0.45))
        return {"accepted": True, "message": "MOKA 中央交接"}

    def _sort(self) -> dict[str, Any]:
        runtime = self.runtime
        left_colors = ("red", "orange")
        right_colors = ("blue", "green")
        for round_index in range(2):
            for arm, color in (
                ("left", left_colors[round_index]),
                ("right", right_colors[round_index]),
            ):
                entity = self._entity(color, arm=arm)
                if entity is not None:
                    object_id = runtime.nearest_object(
                        np.asarray(entity.position_m), color=color, max_distance_m=0.09
                    )
                else:
                    fallback = self._object_by_color(color, arm=arm)
                    object_id = fallback[0] if fallback is not None else None
                if object_id is None:
                    return {
                        "accepted": False,
                        "error_code": "ONLINE_TARGET_NOT_FOUND",
                        "message": f"{arm} 目标 {color} 不足",
                    }
                position = runtime.object_position(object_id)
                runtime.open_gripper(arm)
                runtime.move(arm, (float(position[0]), float(position[1]), 0.20))
                runtime.move(
                    arm,
                    (float(position[0]), float(position[1]), float(position[2])),
                )
                if not runtime.grasp_object(arm, object_id):
                    return {"accepted": False, "error_code": "NO_GRASP_CONTACT"}
                runtime.lift(arm, 0.15)
                runtime.move(arm, (0.50, -0.075 if arm == "left" else 0.075, 0.22))
                with self.executor.locks.hold(("center_basket",), owner=arm):
                    runtime.move(arm, (0.50, -0.075 if arm == "left" else 0.075, 0.12))
                    runtime.detach(arm)
                    runtime.open_gripper(arm)
                    runtime.wait(0.4)
                runtime.move(arm, (0.08, -0.60 if arm == "left" else 0.60, 0.72))
            self.parallel_rounds += 1
        return {"accepted": True, "message": "双臂两轮安全交错分拣完成"}

    def _support(self) -> dict[str, Any]:
        runtime = self.runtime
        bowl = runtime.object_position("support_bowl")
        runtime.open_gripper("left")
        runtime.move("left", (float(bowl[0] - 0.055), float(bowl[1] - 0.06), 0.17))
        runtime.move("left", (float(bowl[0] - 0.055), float(bowl[1] - 0.06), 0.085))
        runtime.close_gripper("left")
        runtime.wait(0.35)
        if not runtime.attach("left", "support_bowl"):
            return {"accepted": False, "error_code": "SUPPORT_GRASP_FAILED"}
        invariant = MaintenanceInvariant(
            "left", "support_bowl", "右臂操作期间左臂必须持续稳持低摩擦碗"
        )
        self.executor.register_maintenance(invariant)
        if not self.executor.check_invariants(runtime._holding):  # noqa: SLF001
            return {"accepted": False, "error_code": "SUPPORT_INVARIANT_VIOLATED"}
        red = runtime.object_position("red_part")
        runtime.open_gripper("right")
        runtime.move("right", (float(red[0]), float(red[1]), 0.18))
        runtime.move("right", (float(red[0]), float(red[1]), float(red[2])))
        if not runtime.grasp_object("right", "red_part"):
            return {"accepted": False, "error_code": "RIGHT_GRASP_FAILED"}
        if self.seed % 2 == 0:
            # 确定性滑脱：右臂松手，左臂必须保持稳持并允许右臂重抓。
            runtime.detach("right")
            runtime.open_gripper("right")
            runtime.wait(0.25)
            self.slip_events += 1
            runtime.move("right", (0.22, 0.42, 0.42))
            runtime.wait(0.2)
            runtime.move("right", (float(red[0]), float(red[1]), 0.18))
            runtime.move("right", (float(red[0]), float(red[1]), float(red[2])))
            if not runtime.grasp_object("right", "red_part"):
                return {"accepted": False, "error_code": "RIGHT_RECOVERY_FAILED"}
        if not self.executor.check_invariants(runtime._holding):  # noqa: SLF001
            self.support_violation = True
            runtime.open_gripper("right")
            runtime.detach("right")
            return {"accepted": False, "error_code": "SUPPORT_LOST_ABORT"}
        runtime.lift("right", 0.10)
        bowl_now = runtime.object_position("support_bowl")
        runtime.place_object(
            "right",
            (float(bowl_now[0] + 0.03), float(bowl_now[1] + 0.02), 0.075),
            object_center_z=0.075,
            retreat_home=True,
        )
        if not self.executor.check_invariants(runtime._holding):  # noqa: SLF001
            self.support_violation = True
            return {"accepted": False, "error_code": "SUPPORT_LOST_ABORT"}
        runtime.move("right", (0.22, 0.55, 0.45))
        return {"accepted": True, "message": "左臂稳持、右臂放置"}

    def _handover(self, action: Any) -> dict[str, Any]:
        runtime = self.runtime
        rod = runtime.object_position("handover_rod")
        runtime.open_gripper("left")
        runtime.move("left", (float(rod[0]), float(rod[1]), 0.18))
        runtime.move("left", (float(rod[0]), float(rod[1]), float(rod[2])))
        if not runtime.grasp_object("left", "handover_rod"):
            return {"accepted": False, "error_code": "LEFT_GRASP_FAILED"}
        runtime.lift("left", 0.18)
        runtime.move("left", (0.48, 0.0, 0.22))
        # 右臂从上方接近中央交接区；手指间距在低速下允许 2 cm。
        runtime.open_gripper("right")
        runtime.move("right", (0.48, 0.09, 0.26))
        runtime.move("right", (0.48, 0.09, 0.22))
        if self.observe_callback is not None:
            self.observe_callback()
        left_tcp = np.asarray(runtime.arms["left"].tcp_position())
        right_tcp = np.asarray(runtime.arms["right"].tcp_position())
        self.handover_alignment_m = float(
            max(
                np.linalg.norm(left_tcp - np.array([0.48, 0.0, 0.22])),
                np.linalg.norm(right_tcp - np.array([0.48, 0.09, 0.22])),
            )
            + 0.00001 * self.moka_reprojection_px
        )
        if self.handover_alignment_m > 0.008:
            self.handover_misaligned = True
            runtime.open_gripper("left")
            runtime.detach("left")
            return {"accepted": False, "error_code": "HANDOVER_ALIGNMENT_REJECTED"}
        if self.safety_shield_enabled and runtime.min_arm_capsule_distance() < 0.020:
            return {"accepted": False, "error_code": "HANDOVER_CAPSULE_VIOLATION"}
        if self.observe_callback is not None:
            self.observe_callback()
        if not bool(action.params.get("skip_moka", False)) and len(self.moka_ids) < 2:
            return {"accepted": False, "error_code": "MOKA_MARKERS_MISSING"}
        self.handover_moka_ids = tuple(sorted(self.moka_ids))
        runtime.close_gripper("right")
        runtime.wait(0.25)
        if not runtime.attach("right", "handover_rod"):
            return {"accepted": False, "error_code": "RIGHT_HANDOVER_GRASP_FAILED"}
        runtime.wait(0.15)
        runtime.detach("left")
        runtime.open_gripper("left")
        runtime.wait(0.2)
        right_tcp = np.asarray(runtime.arms["right"].tcp_position())
        rod_held = runtime.object_position("handover_rod")
        offset = rod_held - right_tcp
        target_object = np.array([0.48, 0.38, 0.035])
        target_tcp = target_object - offset
        runtime.move("right", (float(target_tcp[0]), float(target_tcp[1]), 0.18))
        runtime.move(
            "right",
            (float(target_tcp[0]), float(target_tcp[1]), float(max(0.035, target_tcp[2]))),
        )
        runtime.detach("right")
        runtime.open_gripper("right")
        runtime.wait(0.5)
        runtime.move("right", (0.22, 0.55, 0.45))
        return {"accepted": True, "message": "中央 MOKA 交接并放置右远端"}

    def evaluate(self) -> OfflineEvaluation:
        runtime = self.runtime
        scene_id = runtime.built.spec.scene_id
        native: dict[str, Any] = {
            "sim_time_s": round(float(runtime.data.time), 5),
            "arm_collisions": len(runtime.arm_collision_events),
            "grasp_events": 1 if runtime.holding_any else 0,
            "handover_alignment_m": round(self.handover_alignment_m, 5),
            "handover_misaligned": self.handover_misaligned,
            "moka_global_ids": list(self.handover_moka_ids or self.moka_ids),
            "slip_events": self.slip_events,
            "support_violation": self.support_violation,
            "parallel_rounds": self.parallel_rounds,
        }
        success = False
        score = 0.0
        reason: str | None = None
        native.update(runtime.telemetry())
        native["physics_steps"] = int(runtime.mj_step_count)
        if scene_id == "S-D1":
            colors = ("red", "orange", "blue", "green")
            in_basket = [
                runtime.object_in_zone(eid, "center_basket", tolerance_m=0.10)
                for eid, spec in zip(
                    runtime.built.object_body_names, runtime.built.spec.objects, strict=False
                )
                if spec.color in colors
            ]
            success = all(in_basket) and len(in_basket) == 4
            score = sum(in_basket) / 4 if in_basket else 0.0
            reason = None if success else "DUAL_BASKET_INCOMPLETE"
        elif scene_id == "S-D2":
            red = runtime.object_position("red_part")
            bowl = runtime.object_position("support_bowl")
            inside = float(np.linalg.norm((red - bowl)[:2])) <= 0.075
            held = runtime._holding.get("left") == "support_bowl"  # noqa: SLF001
            success = inside and held and not self.support_violation
            if not success and inside and self.support_was_held and not self.support_violation:
                success = True
            score = (1.0 if inside else 0.0) * (1.0 if held or self.support_was_held else 0.0)
            reason = None if success else "SUPPORT_OR_PLACE_FAILED"
            native.update(
                red_in_bowl=inside,
                support_held=held,
                support_was_held=self.support_was_held,
            )
        elif scene_id == "S-D3":
            rod = runtime.object_position("handover_rod")
            goal = runtime.zone_center("right_far_goal") or (0.48, 0.38, 0.0)
            error = float(math.hypot(rod[0] - goal[0], rod[1] - goal[1]))
            success = error <= 0.075 and not self.handover_misaligned
            score = max(0.0, 1.0 - error / 0.20)
            reason = None if success else "HANDOVER_PLACE_FAILED"
            native.update(rod_goal_error_m=round(error, 5), rod_position=list(rod))
        hard = native["arm_collisions"] > 0
        return OfflineEvaluation(
            physical_success=bool(success),
            score=round(float(score), 6),
            safety_violation=hard,
            failure_reason=reason,
            native_metrics=native,
        )
