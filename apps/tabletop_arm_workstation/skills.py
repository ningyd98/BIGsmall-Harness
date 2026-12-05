"""桌面技能从在线观测取目标，动作统一交给应用中间件执行。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any
from uuid import uuid4

from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillContext, skill

type Position = tuple[float, float, float]

_POSITION_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}


def _position_input(inputs: dict[str, Any], key: str) -> Position | None:
    if key not in inputs:
        return None
    raw = inputs[key]
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 3
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in raw)
    ):
        raise ValueError(f"{key} 需要驱动工作坐标系中的三个有限数值（米）")
    return float(raw[0]), float(raw[1]), float(raw[2])


def _observed_position(context: SkillContext, entity_id: str) -> Position:
    entity = context.world_state.entities.get(entity_id)
    if entity is None or entity.position_m is None:
        raise ValueError(f"在线观测未定位 {entity_id}")
    return entity.position_m


@skill(
    name="scan_workspace",
    description="刷新工作台在线观测，可提供驱动工作坐标系中的 MoveIt 规划目标（米）",
    input_schema={"type": "object", "properties": {"planning_target_m": _POSITION_SCHEMA}},
    preconditions=("estop_clear",),
    postconditions=("workspace_observed",),
    timeout_s=2.0,
)
def scan_workspace(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context
    position = _position_input(inputs, "planning_target_m")
    if position is None:
        yield ActionPayload(action_id=uuid4().hex, kind="observe")
    else:
        yield ActionPayload(action_id=uuid4().hex, kind="eef_pose", target_pose=position)


@skill(
    name="locate_object",
    description="从刷新后的在线观测定位目标物体的三维中心",
    preconditions=("workspace_observed",),
    postconditions=("target_localized",),
    timeout_s=2.0,
)
def locate_object(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    yield ActionPayload(action_id=uuid4().hex, kind="observe", target_object="target")


@skill(
    name="approach_grasp",
    description="将空夹爪对准在线观测的目标中心",
    preconditions=("target_localized", "hand_empty"),
    postconditions=("grasp_aligned",),
    timeout_s=2.0,
)
def approach_grasp(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del inputs
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="APPROACH",
        target_object="target",
        target_pose=_observed_position(context, "target"),
    )


@skill(
    name="grasp",
    description="人工批准后闭合已对准的夹爪并核验持物反馈",
    preconditions=("target_localized", "grasp_aligned", "hand_empty"),
    postconditions=("holding_object",),
    requires_hitl=True,
    timeout_s=2.0,
)
def grasp(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="skill",
        skill_name="GRASP",
        target_object="target",
        params={"gripper": 1.0},
    )


@skill(
    name="transport_and_place",
    description="将持有的物体搬到目标区并释放，核验目标区位置和放开状态",
    input_schema={"type": "object", "properties": {"place_target_m": _POSITION_SCHEMA}},
    preconditions=("holding_object", "goal_localized"),
    postconditions=("object_at_goal", "hand_empty", "gripper_open"),
    irreversible=True,
    timeout_s=2.0,
)
def transport_and_place(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    position = _position_input(inputs, "place_target_m") or _observed_position(context, "goal")
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="PLACE",
        target_object="target",
        target_pose=position,
        params={"gripper": -1.0},
    )


@skill(
    name="open_container",
    description="使用空夹爪操作已定位的把手并核验容器开合反馈",
    preconditions=("hand_empty", "container_handle_localized", "container_closed"),
    postconditions=("container_open",),
    irreversible=True,
    timeout_s=2.0,
)
def open_container(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del inputs
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="OPEN_CONTAINER",
        target_object="container_handle",
        target_pose=_observed_position(context, "container_handle"),
    )


@skill(
    name="recover_dropped_object",
    description="人工批准后从重新定位的位置抓回掉落物并核验持物反馈",
    preconditions=("target_dropped", "target_localized", "hand_empty"),
    postconditions=("holding_object",),
    requires_hitl=True,
    timeout_s=2.0,
)
def recover_dropped_object(
    context: SkillContext, inputs: dict[str, Any]
) -> Iterable[ActionPayload]:
    del inputs
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="GRASP",
        target_object="target",
        target_pose=_observed_position(context, "target"),
        params={"gripper": 1.0},
    )
