"""Core 3 双臂场景：并行分拣、持续稳持与 MOKA 中央交接。"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.perception.multi_object_rgbd import DetectedEntity, MultiObjectFrame
from bigsmall_harness.skills.bimanual_executor import (
    BimanualExecutor,
    MaintenanceInvariant,
)
from bigsmall_harness.skills.generalized_skills import GeneralizedSkill  # noqa: F401


class DualArmSceneSuite:
    def __init__(self, runtime: SceneRuntime, *, seed: int) -> None:
        self.runtime = runtime
        self.seed = seed
        self.online_frame: MultiObjectFrame | None = None
        self.executor = BimanualExecutor()
        self.moka_ids: tuple[int, ...] = ()
        self.handover_moka_ids: tuple[int, ...] = ()
        self.handover_alignment_m = 0.0
        self.handover_misaligned = False
        self.slip_events = 0
        self.support_violation = False
        self.parallel_rounds = 0
        self.observe_callback: Callable[[], MultiObjectFrame | None] | None = None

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
        left_tcp = np.asarray(runtime.arms["left"].tcp_position())
        right_tcp = np.asarray(runtime.arms["right"].tcp_position())
        self.handover_alignment_m = float(
            max(
                np.linalg.norm(left_tcp - np.array([0.48, 0.0, 0.22])),
                np.linalg.norm(right_tcp - np.array([0.48, 0.09, 0.22])),
            )
        )
        if self.handover_alignment_m > 0.008:
            self.handover_misaligned = True
            runtime.open_gripper("left")
            runtime.detach("left")
            return {"accepted": False, "error_code": "HANDOVER_ALIGNMENT_REJECTED"}
        if runtime.min_arm_capsule_distance() < 0.020:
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
            score = (1.0 if inside else 0.0) * (1.0 if held else 0.0)
            reason = None if success else "SUPPORT_OR_PLACE_FAILED"
            native.update(red_in_bowl=inside, support_held=held)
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
