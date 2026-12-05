"""桌面技能从在线观测取目标，动作统一交给应用中间件执行。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any
from uuid import uuid4

from bigsmall_harness.envs.mujoco_rgbd import unproject_image_uv
from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillContext, skill

type Position = tuple[float, float, float]

_MUJOCO_DRIVERS = frozenset({"bigsmall_franka", "mujoco_franka", "bigsmall_mujoco"})
_PLACE_ANCHORS = (
    "goal",
    "table_center",
    "table_left",
    "table_right",
    "table_upper",
    "table_lower",
    "table_upper_left",
    "table_upper_right",
    "table_lower_left",
    "table_lower_right",
)

_POSITION_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}
_OFFSET_XY_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": 2,
}
_IMAGE_UV_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "minItems": 2,
    "maxItems": 2,
}
_NO_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
_PLACE_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "anchor": {"type": "string", "enum": list(_PLACE_ANCHORS)},
        "offset_xy_m": _OFFSET_XY_SCHEMA,
        "place_target_m": _POSITION_SCHEMA,
        "image_uv": _IMAGE_UV_SCHEMA,
    },
    "additionalProperties": False,
}


def _finite_vector(inputs: dict[str, Any], key: str, length: int) -> tuple[float, ...] | None:
    if key not in inputs:
        return None
    raw = inputs[key]
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != length
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in raw)
    ):
        raise ValueError(f"{key} 需要 {length} 个有限数值")
    return tuple(float(value) for value in raw)


def _position_input(inputs: dict[str, Any], key: str) -> Position | None:
    vec = _finite_vector(inputs, key, 3)
    if vec is None:
        return None
    return vec[0], vec[1], vec[2]


def _observed_position(context: SkillContext, entity_id: str) -> Position:
    entity = context.world_state.entities.get(entity_id)
    if entity is None or entity.position_m is None:
        raise ValueError(f"在线观测未定位 {entity_id}")
    return entity.position_m


def _surface_z(context: SkillContext) -> float:
    for entity_id in ("table_center", "goal"):
        entity = context.world_state.entities.get(entity_id)
        if entity is not None and entity.position_m is not None:
            return float(entity.position_m[2])
    return 0.004


def _resolve_anchor_position(context: SkillContext, anchor: str) -> Position:
    anchors = context.world_state.proprio.get("table_anchors_m")
    if isinstance(anchors, dict) and anchor in anchors:
        raw = anchors[anchor]
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw)
        ):
            return (float(raw[0]), float(raw[1]), float(raw[2]))
    if anchor in {"goal", "table_center"}:
        return _observed_position(context, anchor)
    raise ValueError(f"在线观测未提供语义落点锚点 {anchor!r}")


def _resolve_place_position(context: SkillContext, inputs: dict[str, Any]) -> Position:
    explicit = _position_input(inputs, "place_target_m")
    uv = _finite_vector(inputs, "image_uv", 2)
    anchor_raw = inputs.get("anchor")
    if anchor_raw is not None and (
        not isinstance(anchor_raw, str) or anchor_raw not in _PLACE_ANCHORS
    ):
        raise ValueError(f"不支持的落点锚点 {anchor_raw!r}")
    offset_xy = _finite_vector(inputs, "offset_xy_m", 2)

    primary_count = sum(item is not None for item in (explicit, uv, anchor_raw))
    if primary_count > 1:
        raise ValueError("place_target_m、image_uv、anchor 每次只能指定其中一种基准落点")

    surface_z = _surface_z(context)
    if explicit is not None:
        base = explicit
    elif uv is not None:
        u, v = uv
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("image_uv 必须在 [0.0, 1.0] 范围内")
        camera = context.observation.cameras[0] if context.observation.cameras else None
        if camera is None:
            raise ValueError("当前在线观测没有可用于反投影的相机帧")
        projected = unproject_image_uv(camera, u, v, fallback_z_m=surface_z)
        if projected is None:
            raise ValueError("无法从在线相机内参与深度将 image_uv 反投影到桌面")
        base = projected
    else:
        base = _resolve_anchor_position(context, anchor_raw or "goal")

    x, y, z = base
    if offset_xy is not None:
        x += offset_xy[0]
        y += offset_xy[1]

    if explicit is None and uv is None and offset_xy is None and (anchor_raw in (None, "goal")):
        return _observed_position(context, "goal")

    if context.driver_name in _MUJOCO_DRIVERS:
        if not (0.08 <= x <= 0.68 and -0.48 <= y <= 0.48 and -0.025 <= z <= 0.45):
            raise ValueError(f"请求的放置位置 ({x:.3f}, {y:.3f}, {z:.3f}) 超出机械臂安全工作空间")
        if z <= 0.08 and context.observation.calibration_version != "tabletop-synthetic-v1":
            z = min(surface_z, 0.02)
    return (round(x, 5), round(y, 5), round(z, 5))


def _mujoco_grasp(context: SkillContext, *, reapproach: bool = False) -> ActionPayload:
    params = {"gripper": 1.0, "lift": True}
    if reapproach:
        params["reapproach"] = True
    # 已对准时，合爪容差取 80 mm 张开宽度的一半，抬升仍需核验持物。
    # 若需重新接近，继续使用 12 mm 运动容差。
    return ActionPayload(
        action_id=uuid4().hex,
        kind="skill",
        skill_name="GRASP",
        target_object="target",
        target_pose=_observed_position(context, "target"),
        expected_duration_s=11.0 if reapproach else 5.0,
        allowed_error_m=0.012 if reapproach else 0.040,
        params=params,
    )


@skill(
    name="scan_workspace",
    description="刷新工作台在线观测。MuJoCo 扫描使用空参数，MoveIt 可传入规划目标（米）",
    input_schema={
        "type": "object",
        "properties": {"planning_target_m": _POSITION_SCHEMA},
        "additionalProperties": False,
    },
    input_schema_overrides=dict.fromkeys(_MUJOCO_DRIVERS, _NO_INPUT_SCHEMA),
    preconditions=("estop_clear",),
    postconditions=("workspace_observed",),
    timeout_s=2.0,
)
def scan_workspace(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    if context.driver_name in _MUJOCO_DRIVERS and inputs:
        raise ValueError("MuJoCo 扫描工作台只接受空参数")
    position = _position_input(inputs, "planning_target_m")
    if position is None:
        yield ActionPayload(action_id=uuid4().hex, kind="observe")
    else:
        yield ActionPayload(action_id=uuid4().hex, kind="eef_pose", target_pose=position)


@skill(
    name="locate_object",
    description="从刷新后的在线观测定位目标物体的三维中心与桌面空间锚点",
    input_schema=_NO_INPUT_SCHEMA,
    preconditions=("workspace_observed",),
    postconditions=("target_localized",),
    timeout_s=2.0,
)
def locate_object(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    yield ActionPayload(action_id=uuid4().hex, kind="observe", target_object="target")


@skill(
    name="approach_grasp",
    description="将空夹爪移动到在线目标中心上方，再下探对准物体",
    input_schema=_NO_INPUT_SCHEMA,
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
        expected_duration_s=6.0 if context.driver_name in _MUJOCO_DRIVERS else 1.0,
    )


@skill(
    name="grasp",
    description="闭合已对准的夹爪并核验持物反馈，MuJoCo 抓取后抬升确认持物",
    input_schema=_NO_INPUT_SCHEMA,
    preconditions=("target_localized", "grasp_aligned", "hand_empty"),
    postconditions=("holding_object",),
    requires_hitl=True,
    fallback_skill="recover_dropped_object",
    timeout_s=2.0,
)
def grasp(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del inputs
    if context.driver_name in _MUJOCO_DRIVERS:
        yield _mujoco_grasp(context)
        return
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="skill",
        skill_name="GRASP",
        target_object="target",
        params={"gripper": 1.0},
    )


@skill(
    name="transport_and_place",
    description=(
        "把持物放到指定桌面位置并核验。可传 anchor(默认 goal，可选 table_center/左右上下/四角)、"
        "offset_xy_m([dx,dy]米，右+X上+Y)、place_target_m([x,y,z]) 或 image_uv([u,v])"
    ),
    input_schema=_PLACE_INPUT_SCHEMA,
    preconditions=("holding_object", "workspace_observed"),
    postconditions=("object_placed", "hand_empty", "gripper_open"),
    fallback_skill="recover_dropped_object",
    irreversible=True,
    timeout_s=2.0,
)
def transport_and_place(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    mujoco = context.driver_name in _MUJOCO_DRIVERS
    params: dict[str, Any] = {"gripper": -1.0}
    if mujoco:
        params["release"] = True
    position = _resolve_place_position(context, inputs)
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="PLACE",
        target_object="target",
        target_pose=position,
        expected_duration_s=10.0 if mujoco else 1.0,
        params=params,
    )


@skill(
    name="open_container",
    description="使用空夹爪操作已定位的把手并核验容器开合反馈",
    input_schema=_NO_INPUT_SCHEMA,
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
    description="依据掉落判定与重新观测到的位置，对准并抓回物体，核验持物反馈",
    input_schema=_NO_INPUT_SCHEMA,
    preconditions=("target_dropped", "target_localized", "hand_empty"),
    postconditions=("holding_object",),
    requires_hitl=True,
    timeout_s=2.0,
)
def recover_dropped_object(
    context: SkillContext, inputs: dict[str, Any]
) -> Iterable[ActionPayload]:
    del inputs
    if context.driver_name in _MUJOCO_DRIVERS:
        yield _mujoco_grasp(
            context, reapproach=context.world_state.predicates.get("grasp_aligned") is not True
        )
        return
    yield ActionPayload(
        action_id=uuid4().hex,
        kind="eef_pose",
        skill_name="GRASP",
        target_object="target",
        target_pose=_observed_position(context, "target"),
        params={"gripper": 1.0},
    )


@skill(
    name="home_arm",
    description="将机械臂移回初始位置，再刷新工作台观测",
    input_schema=_NO_INPUT_SCHEMA,
    preconditions=("estop_clear",),
    postconditions=("workspace_observed",),
    timeout_s=2.0,
)
def home_arm(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del context, inputs
    yield ActionPayload(action_id=uuid4().hex, kind="skill", skill_name="HOME")
