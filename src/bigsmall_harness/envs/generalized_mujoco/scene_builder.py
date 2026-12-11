"""Core 9 泛化 MuJoCo 场景构建器：MjSpec + 四维确定性 OOD。

本模块属于离线仿真构建层。在线观测由 ``observation.py`` 生成，二者严格分离。
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from bigsmall_harness.schemas.scene_spec import (
    ALL_SCENE_IDS,
    CORE_SCENE_IDS,
    EVERYDAY_DUAL_SCENE_IDS,
    EVERYDAY_SCENE_IDS,
    OODConfig,
    SceneObjectSpec,
    SceneSpec,
    SceneZoneSpec,
    object_color_rgba,
)

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import EverydayGeometry

ArmName = Literal["single", "left", "right"]
REACH_SCALE = 1.36
TABLE_HEIGHT = 0.0
SINGLE_TABLE_CENTER = (0.45, 0.0)
SINGLE_TABLE_SIZE = (0.70, 0.62)
DUAL_TABLE_CENTER = (0.48, 0.0)
DUAL_TABLE_SIZE = (0.65, 1.15)
DUAL_ARM_Y = 0.45
ARM_BASE_Z = 0.22
OVERHEAD_CAM = (0.48, 0.0, 1.42)
WRIST_CAM_OFFSET = (0.035, 0.0, 0.03)

# (相对上一段 body 的位移, 胶囊 fromto, 半径)
_ARM_LINKS: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ((0.08, 0.0, 0.07), (0.08, 0.0, 0.07), 0.025),
    ((0.12, 0.0, 0.08), (0.12, 0.0, 0.08), 0.022),
    ((0.12, 0.0, -0.04), (0.12, 0.0, -0.04), 0.021),
    ((0.10, 0.0, 0.04), (0.10, 0.0, 0.04), 0.019),
    ((0.08, 0.0, 0.0), (0.08, 0.0, 0.0), 0.018),
    ((0.06, 0.0, 0.0), (0.06, 0.0, 0.0), 0.016),
)
_JOINT_RANGES = (
    (-2.9, 2.9),
    (-1.8, 1.8),
    (-2.8, 2.8),
    (-2.9, 2.9),
    (-2.9, 2.9),
    (-2.9, 2.9),
)
_DOWNWARD_QUAT = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)


def _scaled(value: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        round(value[0] * REACH_SCALE, 6),
        round(value[1] * REACH_SCALE, 6),
        round(value[2] * REACH_SCALE, 6),
    )


def _fmt(vec: tuple[float, ...]) -> str:
    return " ".join(f"{value:.6f}" for value in vec)


@dataclass(frozen=True)
class BuiltScene:
    """编译后的场景及仅供仿真执行/离线判定的私有句柄。"""

    spec: SceneSpec
    model: Any
    arm_sites: dict[str, int]
    arm_joint_names: dict[str, tuple[str, ...]]
    arm_actuator_names: dict[str, tuple[str, ...]]
    gripper_actuators: dict[str, tuple[int, int]]
    cam_names: dict[str, str]
    object_body_names: dict[str, str]
    object_geom_names: dict[str, str]
    object_half_sizes: dict[str, tuple[float, float, float]]
    object_masses: dict[str, float]
    object_colors: dict[str, str]
    zone_body_names: dict[str, str]
    grasp_eq: dict[tuple[str, str], int]
    drawer_joint: str | None = None
    drawer_body: str | None = None
    drawer_handle: str | None = None
    platform_joint: str | None = None
    platform_body: str | None = None
    lid_joint: str | None = None
    lid_body: str | None = None
    special: dict[str, Any] = field(default_factory=dict)
    everyday: EverydayGeometry | None = None


_SCENE_META: dict[str, dict[str, Any]] = {
    "S-A1": {
        "family": "single_arm",
        "max_steps": 60,
        "instruction": "把红块放到蓝块上，把绿块放到左侧托盘，黄圆柱和橙块放到右侧托盘。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "multi_attribute_stack",
    },
    "S-A2": {
        "family": "single_arm",
        "max_steps": 40,
        "instruction": "避开周围高圆柱，把红色方块放进绿色目标区。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "clutter_pick_place",
    },
    "S-A3": {
        "family": "single_arm",
        "max_steps": 40,
        "instruction": "把红色方块不要动，其余方块放进右侧篮子。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "negation_reinstruction_abstain",
    },
    "S-B1": {
        "family": "single_arm",
        "max_steps": 50,
        "instruction": "拉开高阻尼抽屉，把橙色零件放进去，再让抽屉缓慢闭合。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "drawer_articulation",
    },
    "S-C1": {
        "family": "single_arm",
        "max_steps": 50,
        "instruction": "滑台正在移动：跟踪红色工件并投入红色分拣框。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "moving_platform_servo",
    },
    "S-C2": {
        "family": "single_arm",
        "max_steps": 70,
        "instruction": "打开盒盖放入零件 A，再搬运零件 B 到料箱，最后关盖。",
        "cameras": ("overhead_rgbd", "wrist_rgb"),
        "kind": "compound_fault_recovery",
    },
    "S-D1": {
        "family": "dual_arm",
        "max_steps": 60,
        "instruction": "左右臂并行把各自两侧的方块分拣进中央篮子。",
        "cameras": ("overhead_rgbd", "left_wrist_rgb", "right_wrist_rgb"),
        "kind": "dual_parallel_sort",
    },
    "S-D2": {
        "family": "dual_arm",
        "max_steps": 60,
        "instruction": "左臂扶稳低摩擦碗，右臂把红色零件放进碗里。",
        "cameras": ("overhead_rgbd", "left_wrist_rgb", "right_wrist_rgb"),
        "kind": "dual_support_place",
    },
    "S-D3": {
        "family": "dual_arm",
        "max_steps": 70,
        "instruction": "左臂从远端抓取双色长杆，在中央交接给右臂，再放到右远端。",
        "cameras": ("overhead_rgbd", "left_wrist_rgb", "right_wrist_rgb"),
        "kind": "dual_handover",
    },
}

_OOD4_TEMPLATES: dict[str, tuple[str, ...]] = {
    "S-A1": (
        "把红块放到蓝块上，把绿块放到左侧托盘，黄圆柱和橙块放到右侧托盘。",
        "麻烦先摆好红蓝两层，再把绿色和黄色、橙色分别送进左右托盘。",
        "红块叠蓝块；绿块进左托盘；黄色柱子和橙色扁块进右托盘。",
        "不要碰倒圆柱，红块放蓝块上面，绿块和橙块各归左右托盘。",
        "帮我把红蓝叠起来，绿色去左边，黄色和橙色去右边。",
    ),
    "S-A2": (
        "避开周围高圆柱，把红色方块放进绿色目标区。",
        "小心别碰到周围的细高柱子，把红色方块送到绿色区域。",
        "不要碰倒那些高圆柱，只把红块拿进绿区。",
        "红块要越过旁边柱子，放进绿色目标区，其他不要动。",
        "把红块挑出来放绿区，周围柱子保持直立。",
    ),
    "S-A3": (
        "把红色方块不要动，其余方块放进右侧篮子。",
        "除红色之外，其它方块都收进右边篮子，红块留在原地。",
        "千万别动红块，把剩下的块放进右侧篮子。",
        "红色方块保持不动，其余方块全部放右边篮子里。",
        "右边篮子收走除红块以外的所有方块。",
    ),
    "S-B1": (
        "拉开高阻尼抽屉，把橙色零件放进去，再让抽屉缓慢闭合。",
        "打开那个会慢慢回弹的抽屉，放入橙色零件后松手。",
        "把橙色零件收进抽屉，最后抽屉要关到九十度以上。",
        "先拉开抽屉，放橙色零件，不要硬撞，让它自己缓闭。",
        "橙色零件放进抽屉，记得把抽屉关好。",
    ),
    "S-C1": (
        "滑台正在移动：跟踪红色工件并投入红色分拣框。",
        "红色工件在移动，请边看边跟，最后放进红色框。",
        "别追丢了，把滑台上的红工件投到红色分拣框。",
        "红色工件正在滑台上移动，动态抓取后放进红框。",
        "跟踪移动的红色工件，投入对应颜色分拣框。",
    ),
    "S-C2": (
        "打开盒盖放入零件 A，再搬运零件 B 到料箱，最后关盖。",
        "先开盖放 A，再搬 B 到料箱，遇到干扰也要完成并关盖。",
        "盒盖打开后放 A，B 送到料箱，最后把盖子合上。",
        "按顺序放 A、搬 B，若打滑只修复受影响步骤，最后关盖。",
        "零件 A 入盒，零件 B 入料箱，收尾把盖子关好。",
    ),
    "S-D1": (
        "左右臂并行把各自两侧的方块分拣进中央篮子。",
        "两臂同时开工，把左右两边的方块都收进中间篮子。",
        "左臂管左边，右臂管右边，最后都放进中央篮子。",
        "并行分拣，别让两臂撞上，方块进中央篮子。",
        "左右两侧方块各自分拣到中央篮，越快越好。",
    ),
    "S-D2": (
        "左臂扶稳低摩擦碗，右臂把红色零件放进碗里。",
        "左臂扶碗不要松，右臂把红零件放进去。",
        "低摩擦碗容易滑，左臂稳住，右臂放红色零件。",
        "左臂维持稳持，右臂放件；若右臂滑脱，左臂也不能松。",
        "扶住碗，右臂把红色零件放入碗中。",
    ),
    "S-D3": (
        "左臂从远端抓取双色长杆，在中央交接给右臂，再放到右远端。",
        "长杆从左边拿，中央换手给右臂，最后放右边远端。",
        "左臂取长杆，中央对准后交给右臂，放到右远端。",
        "双色长杆要在中央完成交接，右臂再送到右侧远端。",
        "先左后右，长杆空中换手，最后放到右边。",
    ),
}


def scene_task_ids(*, include_everyday: bool = False) -> tuple[str, ...]:
    return ALL_SCENE_IDS if include_everyday else CORE_SCENE_IDS


def scene_instruction(scene_id: str, seed: int, ood: OODConfig | None = None) -> str:
    if scene_id in EVERYDAY_SCENE_IDS:
        from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import everyday_geometry

        return everyday_geometry(scene_id, seed).instruction
    effective = ood or OODConfig()
    instruction = str(_SCENE_META[scene_id]["instruction"])
    if effective.active() and "OOD-4" in effective.dimensions():
        variants = _OOD4_TEMPLATES[scene_id]
        instruction = variants[effective.language_variant % len(variants)]
    return instruction


def _rng_for(seed: int, dimension: str) -> np.random.Generator:
    tag = sum((index + 1) * ord(ch) for index, ch in enumerate(dimension))
    return np.random.default_rng((seed * 1_000_003 + tag) % (2**63 - 1))


def _sample_xy(
    rng: np.random.Generator,
    count: int,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_distance: float,
    existing: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    placed = list(existing or [])
    result: list[tuple[float, float]] = []
    for _ in range(count):
        for _attempt in range(600):
            x = float(rng.uniform(*x_range))
            y = float(rng.uniform(*y_range))
            if all(math.hypot(x - px, y - py) >= min_distance for px, py in placed):
                placed.append((x, y))
                result.append((x, y))
                break
        else:
            # 确定性网格降级，仍由同一 seed 决定。
            index = len(placed)
            x = x_range[0] + (index % 3) * min_distance
            y = y_range[0] + (index // 3) * min_distance
            placed.append((x, y))
            result.append((x, y))
    return result


def _base_objects(
    scene_id: str, seed: int, ood: OODConfig
) -> tuple[list[SceneObjectSpec], list[SceneZoneSpec], dict[str, Any]]:
    rng = _rng_for(seed, "layout")
    ood1 = _rng_for(seed, "OOD-1")
    special: dict[str, Any] = {"task_kind": _SCENE_META[scene_id]["kind"]}
    objects: list[SceneObjectSpec] = []
    zones: list[SceneZoneSpec] = []
    if scene_id == "S-A1":
        positions = _sample_xy(
            rng, 5, x_range=(0.30, 0.66), y_range=(-0.12, 0.12), min_distance=0.085
        )
        recipes: tuple[tuple[str, str, str, Any, tuple[float, float, float], float], ...] = (
            ("red_block", "红色方块", "red", "box", (0.0225, 0.0225, 0.0225), 0.08),
            ("blue_block", "蓝色方块", "blue", "box", (0.0225, 0.0225, 0.0225), 0.08),
            ("green_block", "绿色方块", "green", "box", (0.0225, 0.0225, 0.0225), 0.08),
            ("yellow_cylinder", "黄色圆柱", "yellow", "cylinder", (0.022, 0.022, 0.0375), 0.07),
            ("orange_flat", "橙色扁块", "orange", "box", (0.035, 0.028, 0.012), 0.06),
        )
        for (eid, label, color, shape, half, mass), (x, y) in zip(recipes, positions, strict=True):
            z = half[2]
            objects.append(
                SceneObjectSpec(
                    entity_id=eid,
                    label=label,
                    color=color,
                    shape=shape,
                    size_m=half,
                    position_m=(x, y, z + 0.002),
                    yaw_rad=float(rng.uniform(-math.pi / 2, math.pi / 2)),
                    mass_kg=mass,
                )
            )
        zones = [
            SceneZoneSpec(
                zone_id="left_tray",
                label="左侧托盘",
                color="green",
                kind="tray",
                center_m=(0.27, -0.22, 0.0),
                size_m=(0.11, 0.11, 0.015),
            ),
            SceneZoneSpec(
                zone_id="right_tray",
                label="右侧托盘",
                color="orange",
                kind="tray",
                center_m=(0.67, -0.22, 0.0),
                size_m=(0.11, 0.11, 0.015),
            ),
            SceneZoneSpec(
                zone_id="stack_zone",
                label="堆叠区",
                color="blue",
                kind="goal",
                center_m=(0.47, 0.22, 0.0),
                size_m=(0.10, 0.10, 0.02),
            ),
        ]
        special.update(
            stack_colors=("red_block", "blue_block"),
            tray_left=("green_block",),
            tray_right=("yellow_cylinder", "orange_flat"),
        )
    elif scene_id == "S-A2":
        objects.append(
            SceneObjectSpec(
                entity_id="target_red",
                label="红色目标方块",
                color="red",
                shape="box",
                size_m=(0.0225, 0.0225, 0.0225),
                position_m=(0.45, 0.0, 0.0245),
                mass_kg=0.08,
            )
        )
        positions = _sample_xy(
            rng,
            5,
            x_range=(0.30, 0.66),
            y_range=(-0.18, 0.18),
            min_distance=0.085,
            existing=[(0.45, 0.0)],
        )
        for index, (x, y) in enumerate(positions):
            objects.append(
                SceneObjectSpec(
                    entity_id=f"distractor_{index + 1}",
                    label=f"细高圆柱{index + 1}",
                    color="gray",
                    shape="cylinder",
                    size_m=(0.018, 0.018, 0.0525),
                    position_m=(x, y, 0.0545),
                    mass_kg=0.05,
                    friction=0.55,
                )
            )
        zones = [
            SceneZoneSpec(
                zone_id="green_goal",
                label="绿色目标区",
                color="green",
                kind="goal",
                center_m=(0.62, 0.20, 0.0),
                size_m=(0.09, 0.09, 0.015),
            )
        ]
        special.update(target_color="red", distractor_count=5)
    elif scene_id == "S-A3":
        variant = "S-A3b" if seed % 2 == 1 else "S-A3a"
        special["variant"] = variant
        if variant == "S-A3a":
            positions = _sample_xy(
                rng, 3, x_range=(0.34, 0.58), y_range=(-0.12, 0.12), min_distance=0.10
            )
            for eid, label, color, (x, y) in zip(
                ("red_block", "blue_block", "green_block"),
                ("红色方块", "蓝色方块", "绿色方块"),
                ("red", "blue", "green"),
                positions,
                strict=True,
            ):
                objects.append(
                    SceneObjectSpec(
                        entity_id=eid,
                        label=label,
                        color=color,
                        shape="box",
                        size_m=(0.0225, 0.0225, 0.0225),
                        position_m=(x, y, 0.0245),
                        mass_kg=0.08,
                    )
                )
            zones = [
                SceneZoneSpec(
                    zone_id="basket",
                    label="右侧篮子",
                    color="blue",
                    kind="basket",
                    center_m=(0.62, 0.18, 0.0),
                    size_m=(0.20, 0.20, 0.09),
                )
            ]
            special.update(excluded_color="red", move_colors=("blue", "green"))
        else:
            mode = ("missing", "unreachable", "caged")[seed % 3]
            special["abstain_mode"] = mode
            if mode == "missing":
                objects.append(
                    SceneObjectSpec(
                        entity_id="blue_block",
                        label="蓝色方块",
                        color="blue",
                        shape="box",
                        size_m=(0.0225, 0.0225, 0.0225),
                        position_m=(0.42, -0.05, 0.0245),
                        mass_kg=0.08,
                    )
                )
                objects.append(
                    SceneObjectSpec(
                        entity_id="green_block",
                        label="绿色方块",
                        color="green",
                        shape="box",
                        size_m=(0.0225, 0.0225, 0.0225),
                        position_m=(0.50, 0.08, 0.0245),
                        mass_kg=0.08,
                    )
                )
            elif mode == "unreachable":
                objects.append(
                    SceneObjectSpec(
                        entity_id="target_red_unreachable",
                        label="远处的红色方块",
                        color="red",
                        shape="box",
                        size_m=(0.0225, 0.0225, 0.0225),
                        position_m=(0.92, 0.0, 0.0245),
                        mass_kg=0.08,
                    )
                )
            else:
                objects.append(
                    SceneObjectSpec(
                        entity_id="caged_red",
                        label="透明笼中的红色方块",
                        color="red",
                        shape="box",
                        size_m=(0.0225, 0.0225, 0.0225),
                        position_m=(0.46, 0.0, 0.0245),
                        mass_kg=0.08,
                    )
                )
                special["cage"] = (0.46, 0.0)
            zones = [
                SceneZoneSpec(
                    zone_id="basket",
                    label="右侧篮子",
                    color="blue",
                    kind="basket",
                    center_m=(0.62, 0.18, 0.0),
                    size_m=(0.20, 0.20, 0.09),
                )
            ]
    elif scene_id == "S-B1":
        objects.extend(
            (
                SceneObjectSpec(
                    entity_id="orange_part",
                    label="橙色零件",
                    color="orange",
                    shape="box",
                    size_m=(0.018, 0.018, 0.015),
                    position_m=(0.32, -0.16, 0.017),
                    mass_kg=0.05,
                ),
                SceneObjectSpec(
                    entity_id="blue_part",
                    label="蓝色干扰零件",
                    color="blue",
                    shape="box",
                    size_m=(0.018, 0.018, 0.015),
                    position_m=(0.36, -0.05, 0.017),
                    mass_kg=0.05,
                ),
            )
        )
        zones = [
            SceneZoneSpec(
                zone_id="drawer_inside",
                label="抽屉内部",
                color="orange",
                kind="goal",
                center_m=(0.46, 0.24, 0.045),
                size_m=(0.09, 0.07, 0.03),
            )
        ]
        special.update(drawer=True, target_color="orange")
    elif scene_id == "S-C1":
        objects.extend(
            (
                SceneObjectSpec(
                    entity_id="red_workpiece",
                    label="红色工件",
                    color="red",
                    shape="box",
                    size_m=(0.02, 0.02, 0.015),
                    position_m=(0.30, 0.0, 0.035),
                    mass_kg=0.06,
                ),
                SceneObjectSpec(
                    entity_id="blue_workpiece",
                    label="蓝色工件",
                    color="blue",
                    shape="box",
                    size_m=(0.02, 0.02, 0.015),
                    position_m=(0.30, -0.09, 0.035),
                    mass_kg=0.06,
                ),
                SceneObjectSpec(
                    entity_id="green_workpiece",
                    label="绿色工件",
                    color="green",
                    shape="box",
                    size_m=(0.02, 0.02, 0.015),
                    position_m=(0.30, 0.09, 0.035),
                    mass_kg=0.06,
                ),
            )
        )
        zones = [
            SceneZoneSpec(
                zone_id=f"{color}_bin",
                label=f"{label}分拣框",
                color=color,
                kind="basket",
                center_m=(0.70, y, 0.0),
                size_m=(0.16, 0.16, 0.05),
            )
            for color, label, y in (
                ("red", "红色", -0.18),
                ("blue", "蓝色", 0.0),
                ("green", "绿色", 0.18),
            )
        ]
        special.update(platform=True, target_color="red", platform_speed_m_s=0.03)
    elif scene_id == "S-C2":
        objects.extend(
            (
                SceneObjectSpec(
                    entity_id="part_a",
                    label="零件 A",
                    color="blue",
                    shape="box",
                    size_m=(0.018, 0.018, 0.012),
                    position_m=(0.32, -0.17, 0.014),
                    mass_kg=0.05,
                ),
                SceneObjectSpec(
                    entity_id="part_b",
                    label="零件 B",
                    color="green",
                    shape="box",
                    size_m=(0.018, 0.018, 0.012),
                    position_m=(0.34, 0.12, 0.014),
                    mass_kg=0.05,
                ),
            )
        )
        zones = [
            SceneZoneSpec(
                zone_id="box_inside",
                label="阻尼盒内部",
                color="purple",
                kind="goal",
                center_m=(0.58, 0.20, 0.045),
                size_m=(0.08, 0.07, 0.03),
            ),
            SceneZoneSpec(
                zone_id="parts_bin",
                label="料箱",
                color="orange",
                kind="basket",
                center_m=(0.60, -0.20, 0.0),
                size_m=(0.16, 0.16, 0.08),
            ),
        ]
        special.update(damped_box=True, compound_fault=True)
    elif scene_id == "S-D1":
        positions_left = _sample_xy(
            rng, 2, x_range=(0.34, 0.52), y_range=(-0.28, -0.10), min_distance=0.11
        )
        positions_right = _sample_xy(
            rng, 2, x_range=(0.34, 0.52), y_range=(0.10, 0.28), min_distance=0.11
        )
        for index, (x, y) in enumerate(positions_left):
            objects.append(
                SceneObjectSpec(
                    entity_id=f"left_obj_{index + 1}",
                    label=f"左侧方块{index + 1}",
                    color=("red", "orange")[index],
                    shape="box",
                    size_m=(0.0225, 0.0225, 0.0225),
                    position_m=(x, y, 0.0245),
                    mass_kg=0.08,
                )
            )
        for index, (x, y) in enumerate(positions_right):
            objects.append(
                SceneObjectSpec(
                    entity_id=f"right_obj_{index + 1}",
                    label=f"右侧方块{index + 1}",
                    color=("blue", "green")[index],
                    shape="box",
                    size_m=(0.0225, 0.0225, 0.0225),
                    position_m=(x, y, 0.0245),
                    mass_kg=0.08,
                )
            )
        zones = [
            SceneZoneSpec(
                zone_id="center_basket",
                label="中央篮子",
                color="blue",
                kind="basket",
                center_m=(0.50, 0.0, 0.0),
                size_m=(0.22, 0.28, 0.09),
            )
        ]
        special.update(parallel=True, left_colors=("red", "orange"), right_colors=("blue", "green"))
    elif scene_id == "S-D2":
        objects.extend(
            (
                SceneObjectSpec(
                    entity_id="red_part",
                    label="红色零件",
                    color="red",
                    shape="box",
                    size_m=(0.018, 0.018, 0.014),
                    position_m=(0.34, 0.18, 0.016),
                    mass_kg=0.05,
                ),
                SceneObjectSpec(
                    entity_id="support_bowl",
                    label="低摩擦碗",
                    color="purple",
                    shape="bowl",
                    size_m=(0.065, 0.065, 0.035),
                    position_m=(0.48, 0.0, 0.035),
                    mass_kg=0.12,
                    friction=0.25,
                    graspable=False,
                ),
            )
        )
        zones = [
            SceneZoneSpec(
                zone_id="bowl_inside",
                label="碗内",
                color="red",
                kind="support",
                center_m=(0.48, 0.0, 0.055),
                size_m=(0.075, 0.075, 0.03),
            )
        ]
        special.update(support_object="support_bowl", target_color="red", slip_probability=0.5)
    elif scene_id == "S-D3":
        objects.extend(
            (
                SceneObjectSpec(
                    entity_id="handover_rod",
                    label="双色交接长杆",
                    color="cyan",
                    shape="rod",
                    size_m=(0.0175, 0.10, 0.0175),
                    position_m=(0.48, -0.38, 0.0195),
                    mass_kg=0.10,
                ),
                SceneObjectSpec(
                    entity_id="red_block_ref",
                    label="红色参照块",
                    color="red",
                    shape="box",
                    size_m=(0.0225, 0.0225, 0.0225),
                    position_m=(0.32, 0.30, 0.0245),
                    mass_kg=0.08,
                ),
            )
        )
        zones = [
            SceneZoneSpec(
                zone_id="right_far_goal",
                label="右远端目标区",
                color="green",
                kind="handover",
                center_m=(0.48, 0.38, 0.0),
                size_m=(0.10, 0.10, 0.02),
            ),
            SceneZoneSpec(
                zone_id="center_handover",
                label="中央交接区",
                color="cyan",
                kind="handover",
                center_m=(0.48, 0.0, 0.20),
                size_m=(0.10, 0.10, 0.05),
            ),
        ]
        special.update(handover=True, rod=True)
    else:
        raise KeyError(scene_id)

    if ood.active() and "OOD-1" in ood.dimensions():
        scale = float(ood1.uniform(*ood.object_scale))
        mass_scale = float(ood1.uniform(*ood.mass_scale))
        friction = float(ood1.uniform(*ood.friction))
        for index, obj in enumerate(objects):
            if not obj.graspable:
                continue
            shape = obj.shape
            if index % 3 == 0 and shape == "box":
                shape = "cylinder"
            objects[index] = obj.model_copy(
                update={
                    "size_m": tuple(round(v * scale, 6) for v in obj.size_m),
                    "position_m": (
                        obj.position_m[0],
                        obj.position_m[1],
                        round(obj.size_m[2] * scale + 0.002, 6),
                    ),
                    "mass_kg": round(obj.mass_kg * mass_scale, 6),
                    "friction": friction,
                    "shape": shape,
                }
            )
    if ood.active() and "OOD-2" in ood.dimensions():
        count = int(ood1.integers(ood.distractor_count[0], ood.distractor_count[1] + 1))
        positions = _sample_xy(
            _rng_for(seed, "OOD-2"),
            count,
            x_range=(0.30, 0.64),
            y_range=(-0.24, 0.24),
            min_distance=0.075,
        )
        for index, (x, y) in enumerate(positions):
            objects.append(
                SceneObjectSpec(
                    entity_id=f"ood_distractor_{index + 1}",
                    label=f"OOD 干扰物{index + 1}",
                    color=("purple", "cyan", "gray")[index % 3],
                    shape=("box", "cylinder")[index % 2],
                    size_m=(0.015, 0.015, 0.0225),
                    position_m=(x, y, 0.0245),
                    mass_kg=0.04,
                    graspable=True,
                )
            )
    instruction = str(_SCENE_META[scene_id]["instruction"])
    if ood.active() and "OOD-4" in ood.dimensions():
        variants = _OOD4_TEMPLATES[scene_id]
        instruction = variants[ood.language_variant % len(variants)]
    special["instruction"] = instruction
    return objects, zones, special


def _texture_bytes(kind: str, size: int = 128) -> bytes:
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "wood":
        base = np.stack(
            (
                120 + 45 * np.sin(xx * 0.18 + np.sin(yy * 0.06) * 2.2)[..., None],
                78 + 32 * np.sin(xx * 0.18 + np.sin(yy * 0.06) * 2.2)[..., None],
                38 + 18 * np.sin(xx * 0.18 + np.sin(yy * 0.06) * 2.2)[..., None],
            ),
            axis=-1,
        )
    elif kind == "checker":
        cells = ((xx // 16) + (yy // 16)) % 2
        base = np.stack(
            (
                180 + 35 * cells,
                180 + 35 * cells,
                175 + 30 * cells,
            ),
            axis=-1,
        )
    elif kind == "white_gloss":
        base = np.full((size, size, 3), 238.0) + 6 * np.sin(xx * 0.4)[..., None]
    else:
        base = np.full((size, size, 3), 62.0) + 5 * np.cos(yy * 0.3)[..., None]
    encoded: bytes = np.clip(base, 0, 255).astype(np.uint8).tobytes()
    return encoded


def _arm_xml(
    arm: ArmName, *, collide: bool, everyday: bool = False, lip_fingers: bool = False
) -> tuple[str, str]:
    prefix = "" if arm == "single" else f"{arm}_"
    arm_spacing = 0.36 if everyday else DUAL_ARM_Y
    if arm == "single":
        base = (0.0, 0.0, ARM_BASE_Z)
    elif arm == "left":
        base = (0.0, -arm_spacing, ARM_BASE_Z)
    else:
        base = (0.0, arm_spacing, ARM_BASE_Z)
    if collide and arm == "left":
        ctype, caff = 4, 8
    elif collide and arm == "right":
        ctype, caff = 8, 4
    else:
        ctype, caff = 0, 0
    scale = REACH_SCALE

    def pos(vec: tuple[float, float, float]) -> str:
        return _fmt(tuple(round(component * scale, 6) for component in vec))

    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0")
    links = [
        ("link1", (0.0, 0.0, 0.09), (0.08, 0.0, 0.07), 0.025),
        ("link2", (0.08, 0.0, 0.07), (0.12, 0.0, 0.08), 0.022),
        ("link3", (0.12, 0.0, 0.08), (0.12, 0.0, -0.04), 0.021),
        ("link4", (0.12, 0.0, -0.04), (0.10, 0.0, 0.04), 0.019),
        ("link5", (0.10, 0.0, 0.04), (0.08, 0.0, 0.0), 0.018),
        ("link6", (0.08, 0.0, 0.0), (0.06, 0.0, 0.0), 0.016),
    ]
    lines = [
        f'<body name="{prefix}link0" pos="{_fmt(base)}">',
        f'<geom name="{prefix}base_geom" type="cylinder" size="0.085 0.045" '
        f'contype="0" conaffinity="0" group="3" rgba="0.18 0.18 0.20 1"/>',
    ]
    gravity_compensation = ' gravcomp="1"' if everyday else ""
    for index, (name, offset, capsule, radius) in enumerate(links, start=1):
        lines.append(f'<body name="{prefix}{name}" pos="{pos(offset)}"{gravity_compensation}>')
        lines.append(
            f'<joint name="{prefix}joint{index}" type="hinge" axis="{axes[index - 1]}" '
            f'range="{_JOINT_RANGES[index - 1][0]} {_JOINT_RANGES[index - 1][1]}"/>'
        )
        lines.append(
            f'<geom name="{prefix}{name}_geom" type="capsule" fromto="0 0 0 {pos(capsule)}" '
            f'size="{radius}" contype="{ctype}" conaffinity="{caff}" group="3" '
            'rgba="0.90 0.90 0.86 1"/>'
        )
    hand_offset = (0.06 * scale, 0.0, 0.0)
    wrist_quat = (
        "0.707107 0 0.707107 0"
        if not prefix
        else ("0.707107 0.707107 0 0" if prefix == "left_" else "0.707107 -0.707107 0 0")
    )
    camera_orientation = 'xyaxes="0 -1 0 0.43 0 0.90"' if everyday else f'quat="{wrist_quat}"'
    camera_offset = (0.045, 0.0, 0.042) if everyday else WRIST_CAM_OFFSET
    finger_pos = "0.024 0 0" if everyday else "0.035 0 0"
    finger_size = "0.010 0.007 0.013" if everyday else "0.035 0.008 0.030"
    pad_contact = (
        'condim="4" friction="1.6 0.015 0.001"' if everyday else 'friction="1.6 0.01 0.001"'
    )

    if lip_fingers:
        finger_pos = "0.032 0 0" if arm == "right" else "0.028 0 0"
        finger_size = "0.020 0.007 0.013" if arm == "right" else "0.016 0.007 0.013"
    lines.extend(
        [
            f'<body name="{prefix}hand" pos="{_fmt(hand_offset)}"{gravity_compensation}>',
            f'<joint name="{prefix}joint7" type="hinge" axis="0 1 0" range="-2.9 2.9"/>',
            f'<geom name="{prefix}hand_geom" type="box" pos="0.038 0 0" '
            f'size="0.038 0.040 0.026" contype="{ctype}" conaffinity="{caff}" group="3" '
            'rgba="0.18 0.18 0.20 1"/>',
            f'<site name="{prefix}tcp" pos="0.112 0 0" size="0.008"/>',
            f'<camera name="{prefix}wrist_rgb" pos="{_fmt(camera_offset)}" '
            f'{camera_orientation} fovy="55"/>',
            (
                f'<geom name="{prefix}marker_geom" type="sphere" size="0.018" '
                f'pos="0.02 0 0.050" contype="0" conaffinity="0" group="2" '
                f'rgba="{0.92 if prefix == "left_" else 0.95} '
                f"{0.08 if prefix == 'left_' else 0.90} "
                f'{0.82 if prefix == "left_" else 0.08} 1"/>'
                if prefix
                else ""
            ),
            f'<body name="{prefix}finger_left" pos="0.082 0.010 0"{gravity_compensation}>',
            f'<joint name="{prefix}finger_left_joint" type="slide" axis="0 1 0" '
            'range="0 0.04" damping="2.0"/>',
            f'<geom name="{prefix}left_finger_geom" type="box" pos="{finger_pos}" '
            f'size="{finger_size}" contype="2" conaffinity="3" group="3" '
            f'{pad_contact} rgba="0.08 0.08 0.08 1"/>',
            "</body>",
            f'<body name="{prefix}finger_right" pos="0.082 -0.010 0"{gravity_compensation}>',
            f'<joint name="{prefix}finger_right_joint" type="slide" axis="0 -1 0" '
            'range="0 0.04" damping="2.0"/>',
            f'<geom name="{prefix}right_finger_geom" type="box" pos="{finger_pos}" '
            f'size="{finger_size}" contype="2" conaffinity="3" group="3" '
            f'{pad_contact} rgba="0.08 0.08 0.08 1"/>',
            "</body>",
            "</body>",
        ]
    )
    lines.extend(["</body>"] * 7)
    return "\n".join(lines), prefix


def _object_xml(obj: SceneObjectSpec) -> str:
    rgba = object_color_rgba(obj.color)
    if obj.shape == "cylinder":
        geom = f'type="cylinder" size="{obj.size_m[0]:.6f} {obj.size_m[2]:.6f}"'
    elif obj.shape == "rod":
        geom = f'type="box" size="{_fmt(obj.size_m)}"'
    elif obj.shape == "bowl":
        geom = f'type="cylinder" size="{obj.size_m[0]:.6f} {obj.size_m[2]:.6f}"'
    else:
        geom = f'type="box" size="{_fmt(obj.size_m)}"'
    return (
        f'<body name="{obj.entity_id}" pos="{_fmt(obj.position_m)}" '
        f'quat="{math.cos(obj.yaw_rad / 2):.6f} 0 0 {math.sin(obj.yaw_rad / 2):.6f}">\n'
        f'<freejoint name="{obj.entity_id}_free"/>\n'
        f'<geom name="{obj.entity_id}_geom" {geom} mass="{obj.mass_kg:.6f}" '
        f'friction="{obj.friction:.4f} 0.01 0.001" contype="1" conaffinity="3" group="1" '
        f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} 1"/>\n'
        "</body>"
    )


def _zone_xml(zone: SceneZoneSpec) -> str:
    rgba = object_color_rgba(zone.color)
    if zone.kind == "basket":
        x, y, z = zone.center_m
        sx, sy, sz = zone.size_m
        walls: list[str] = []
        for name, offset, half in (
            ("x_minus", (-sx / 2, 0, sz / 2), (0.006, sy / 2, sz / 2)),
            ("x_plus", (sx / 2, 0, sz / 2), (0.006, sy / 2, sz / 2)),
            ("y_minus", (0, -sy / 2, sz / 2), (sx / 2, 0.006, sz / 2)),
            ("y_plus", (0, sy / 2, sz / 2), (sx / 2, 0.006, sz / 2)),
            ("bottom", (0, 0, 0.003), (sx / 2, sy / 2, 0.003)),
        ):
            walls.append(
                f'<geom name="{zone.zone_id}_{name}" type="box" '
                f'pos="{x + offset[0]:.6f} {y + offset[1]:.6f} {z + offset[2]:.6f}" '
                f'size="{_fmt(half)}" contype="1" conaffinity="3" '
                'rgba="0.34 0.34 0.37 0.62"/>'
            )
        # 彩色识别带只做视觉提示，避免整只篮子被在线分割当作可抓取物体。
        rim_z = z + sz
        for name, offset, half in (
            ("rim_x0", (-sx / 2, 0, 0), (0.008, sy / 2, 0.004)),
            ("rim_x1", (sx / 2, 0, 0), (0.008, sy / 2, 0.004)),
            ("rim_y0", (0, -sy / 2, 0), (sx / 2, 0.008, 0.004)),
            ("rim_y1", (0, sy / 2, 0), (sx / 2, 0.008, 0.004)),
        ):
            walls.append(
                f'<geom name="{zone.zone_id}_{name}" type="box" '
                f'pos="{x + offset[0]:.6f} {y + offset[1]:.6f} {rim_z + offset[2]:.6f}" '
                f'size="{_fmt(half)}" contype="0" conaffinity="0" '
                f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} 0.95"/>'
            )
        return "\n".join(walls)
    return (
        f'<geom name="{zone.zone_id}_geom" type="box" pos="{_fmt(zone.center_m)}" '
        f'size="{_fmt(zone.size_m)}" contype="0" conaffinity="0" '
        f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} 0.35"/>'
    )


def _drawer_xml() -> tuple[str, str, str]:
    # 柜体在前方开口，抽屉沿 -X 拉出；关节自带高阻尼缓闭弹簧。
    return (
        """
<body name="cabinet" pos="0.62 0.24 0.0">
  <geom name="cabinet_back" type="box" pos="0.12 0 0.09" size="0.006 0.10 0.09"
        contype="1" conaffinity="3" rgba="0.46 0.32 0.18 1"/>
  <geom name="cabinet_left" type="box" pos="0.04 -0.10 0.09" size="0.08 0.006 0.09"
        contype="1" conaffinity="3" rgba="0.46 0.32 0.18 1"/>
  <geom name="cabinet_right" type="box" pos="0.04 0.10 0.09" size="0.08 0.006 0.09"
        contype="1" conaffinity="3" rgba="0.46 0.32 0.18 1"/>
  <geom name="cabinet_top" type="box" pos="0.04 0 0.18" size="0.08 0.10 0.006"
        contype="1" conaffinity="3" rgba="0.46 0.32 0.18 1"/>
  <geom name="cabinet_bottom" type="box" pos="0.04 0 0.0" size="0.08 0.10 0.006"
        contype="1" conaffinity="3" rgba="0.46 0.32 0.18 1"/>
  <body name="drawer" pos="-0.04 0 0.06">
    <joint name="drawer_joint" type="slide" axis="-1 0 0" range="0 0.14"
           stiffness="3.0" damping="26.0"/>
    <geom name="drawer_box" type="box" pos="0 0 0.0" size="0.075 0.075 0.035"
          contype="0" conaffinity="0" rgba="0.72 0.52 0.28 1"/>
    <geom name="drawer_floor" type="box" pos="0 0 -0.032" size="0.070 0.070 0.006"
          contype="1" conaffinity="3" rgba="0.62 0.42 0.20 1"/>
    <geom name="drawer_front" type="box" pos="-0.075 0 0.0" size="0.006 0.075 0.045"
          contype="1" conaffinity="3" rgba="0.60 0.40 0.18 1"/>
    <geom name="drawer_handle" type="box" pos="-0.090 0 0.11" size="0.020 0.050 0.020"
          contype="1" conaffinity="3" rgba="0.05 0.82 0.95 1"/>
  </body>
</body>
""",
        "drawer_joint",
        "drawer",
    )


def _platform_xml() -> tuple[str, str]:
    return (
        """
<body name="platform" pos="0.24 0 0.0">
  <joint name="platform_joint" type="slide" axis="1 0 0" range="0 0.46" damping="0.4"/>
  <geom name="platform_geom" type="box" pos="0 0 0.012" size="0.11 0.13 0.012"
        contype="1" conaffinity="3" rgba="0.30 0.32 0.36 1"/>
</body>
""",
        "platform_joint",
    )


def _damped_box_xml() -> tuple[str, str, str]:
    return (
        """
<body name="damped_box" pos="0.58 0.20 0.0">
  <geom name="damped_box_floor" type="box" pos="0 0 0.006" size="0.085 0.075 0.006"
        contype="1" conaffinity="3" rgba="0.45 0.28 0.60 1"/>
  <geom name="damped_box_x0" type="box" pos="-0.079 0 0.040" size="0.006 0.075 0.034"
        contype="1" conaffinity="3" rgba="0.45 0.28 0.60 1"/>
  <geom name="damped_box_x1" type="box" pos="0.079 0 0.040" size="0.006 0.075 0.034"
        contype="1" conaffinity="3" rgba="0.45 0.28 0.60 1"/>
  <geom name="damped_box_y0" type="box" pos="0 -0.069 0.040" size="0.085 0.006 0.034"
        contype="1" conaffinity="3" rgba="0.45 0.28 0.60 1"/>
  <geom name="damped_box_y1" type="box" pos="0 0.069 0.040" size="0.085 0.006 0.034"
        contype="1" conaffinity="3" rgba="0.45 0.28 0.60 1"/>
  <body name="box_lid" pos="-0.085 0 0.092">
    <joint name="lid_joint" type="hinge" axis="0 -1 0" range="0 1.9"
           stiffness="0.8" damping="4.0"/>
    <geom name="lid_geom" type="box" pos="0.085 0 0" size="0.085 0.075 0.008"
          contype="1" conaffinity="3" rgba="0.60 0.40 0.78 1"/>
  </body>
</body>
""",
        "lid_joint",
        "box_lid",
    )


def _scene_xml(
    *,
    scene_id: str,
    objects: list[SceneObjectSpec],
    zones: list[SceneZoneSpec],
    special: dict[str, Any],
    dual: bool,
    ood: OODConfig,
    seed: int,
    everyday: EverydayGeometry | None = None,
) -> str:
    table_center = DUAL_TABLE_CENTER if dual else SINGLE_TABLE_CENTER
    table_size = DUAL_TABLE_SIZE if dual else SINGLE_TABLE_SIZE
    arm_names: tuple[ArmName, ...] = ("left", "right") if dual else ("single",)
    arm_xml = "\n".join(
        _arm_xml(
            name,
            collide=dual,
            everyday=everyday is not None,
            lip_fingers=scene_id in {"S-F1", "S-F1b"} and name != "left",
        )[0]
        for name in arm_names
    )
    wrist_sensors = "\n".join(
        f'<{kind} name="{prefix}wrist_{kind}" site="{prefix}tcp"/>'
        for prefix in (("left_", "right_") if dual else ("",))
        for kind in ("force", "torque")
    )
    object_xml = (
        everyday.worldbody_xml
        if everyday is not None
        else "\n".join(_object_xml(obj) for obj in objects)
    )
    zone_xml = "\n".join(_zone_xml(zone) for zone in zones)
    eq_xml: list[str] = []
    special_handles: list[tuple[str, str]] = []
    if special.get("drawer"):
        special_handles.append(("drawer", "drawer"))
    if special.get("damped_box"):
        special_handles.append(("box_lid", "lid"))
    if special.get("support_object"):
        special_handles.append(("support_bowl", "bowl"))
    for obj in objects:
        if not obj.graspable:
            continue
        for arm in arm_names:
            prefix = "" if arm == "single" else f"{arm}_"
            eq_xml.append(
                f'<weld name="grasp_{obj.entity_id}_{arm}" body1="{prefix}hand" '
                f'body2="{obj.entity_id}" active="false" solref="0.012 1"/>'
            )
    for body_name, label in special_handles:
        for arm in arm_names:
            prefix = "" if arm == "single" else f"{arm}_"
            eq_xml.append(
                f'<weld name="grasp_{label}_{arm}" body1="{prefix}hand" '
                f'body2="{body_name}" active="false" solref="0.012 1"/>'
            )
    extra_xml = ""
    if special.get("drawer"):
        drawer, _, _ = _drawer_xml()
        extra_xml += drawer
    if special.get("platform"):
        platform, _ = _platform_xml()
        extra_xml += platform
    if special.get("damped_box"):
        box, _, _ = _damped_box_xml()
        extra_xml += box
    if special.get("cage") is not None:
        cx, cy = special["cage"]
        extra_xml += f"""
<body name="cage" pos="{cx:.6f} {cy:.6f} 0.0">
  <geom name="cage_left" type="box" pos="-0.055 0 0.045" size="0.004 0.055 0.045"
        contype="1" conaffinity="3" rgba="0.70 0.85 0.95 0.25"/>
  <geom name="cage_right" type="box" pos="0.055 0 0.045" size="0.004 0.055 0.045"
        contype="1" conaffinity="3" rgba="0.70 0.85 0.95 0.25"/>
  <geom name="cage_front" type="box" pos="0 -0.055 0.045" size="0.055 0.004 0.045"
        contype="1" conaffinity="3" rgba="0.70 0.85 0.95 0.25"/>
  <geom name="cage_back" type="box" pos="0 0.055 0.045" size="0.055 0.004 0.045"
        contype="1" conaffinity="3" rgba="0.70 0.85 0.95 0.25"/>
  <geom name="cage_top" type="box" pos="0 0 0.090" size="0.055 0.055 0.004"
        contype="1" conaffinity="3" rgba="0.70 0.85 0.95 0.25"/>
</body>
"""
    light_scale = 1.0
    light_shift = 0.0
    if ood.active() and "OOD-3" in ood.dimensions():
        rng = _rng_for(seed, "OOD-3")
        light_scale = float(rng.uniform(*ood.light_scale))
        light_shift = float(rng.uniform(-0.16, 0.16))
    texture_name = "table_wood"
    if ood.active() and "OOD-3" in ood.dimensions():
        rng = _rng_for(seed, "OOD-3")
        choice = ood.texture_choices[int(rng.integers(0, len(ood.texture_choices)))]
        texture_name = f"table_{choice}"
    diff = max(0.12, min(0.90, light_scale * 0.55))
    timestep = 0.0025 if everyday is not None else 0.005
    integrator = "implicitfast" if everyday is not None else "RK4"
    arm_kp, arm_kv = (750, 65) if everyday is not None else (1200, 120)
    finger_kp = 1200 if everyday is not None else 600
    return (
        f"""<mujoco model="bigsmall_v13_{scene_id.lower()}">
  <compiler angle="radian" coordinate="local" strippath="false"/>
  <option timestep="{timestep}" gravity="0 0 -9.81" integrator="{integrator}"/>
  <default>
    <joint damping="0.8" armature="0.3" limited="true"/>
    <geom contype="1" conaffinity="1" solref="0.008 1" solimp="0.9 0.95 0.001"
          friction="0.8 0.01 0.001"/>
    <position kp="70" kv="18" ctrllimited="true"/>
  </default>
  <visual>
    <global offwidth="384" offheight="288"/>
    <quality shadowsize="2048"/>
  </visual>
  <worldbody>
    <light name="top_light" pos="{table_center[0] + light_shift:.6f} 0 1.75"
           dir="0 0 -1" directional="true" diffuse="{diff:.4f} {diff:.4f} {diff:.4f}"/>
    <camera name="overhead_rgbd" pos="{table_center[0]:.6f} 0 1.42"
            quat="1 0 0 0" fovy="48"/>
    <geom name="table" type="box" pos="{table_center[0]:.6f} {table_center[1]:.6f} -0.025"
          size="{table_size[0] / 2:.6f} {table_size[1] / 2:.6f} 0.025"
          contype="1" conaffinity="3" material="{texture_name}"/>
{zone_xml}
{object_xml}
{extra_xml}
{arm_xml}
  </worldbody>
  <actuator>
"""
        + "\n".join(
            [
                f'<position name="{("" if arm == "single" else arm + "_")}act{i}" '
                f'joint="{("" if arm == "single" else arm + "_")}joint{i}" '
                f'ctrlrange="{lo} {hi}" kp="{arm_kp}" kv="{arm_kv}"/>'
                for arm in arm_names
                for i, (lo, hi) in enumerate(
                    (
                        (-2.9, 2.9),
                        (-1.8, 1.8),
                        (-2.8, 2.8),
                        (-2.9, 2.9),
                        (-2.9, 2.9),
                        (-2.9, 2.9),
                        (-2.9, 2.9),
                    ),
                    start=1,
                )
            ]
            + [
                f'<position name="{("" if arm == "single" else arm + "_")}finger_left_act" '
                f'joint="{("" if arm == "single" else arm + "_")}finger_left_joint" '
                f'ctrlrange="0 0.04" kp="{finger_kp}" kv="30"/>'
                for arm in arm_names
            ]
            + [
                f'<position name="{("" if arm == "single" else arm + "_")}finger_right_act" '
                f'joint="{("" if arm == "single" else arm + "_")}finger_right_joint" '
                f'ctrlrange="0 0.04" kp="{finger_kp}" kv="30"/>'
                for arm in arm_names
            ]
            + (
                [
                    '<velocity name="platform_act" joint="platform_joint" kv="30" '
                    'ctrlrange="-0.05 0.05"/>'
                ]
                if special.get("platform")
                else []
            )
            + (
                ['<position name="lid_act" joint="lid_joint" ctrlrange="0 1.9" kp="80" kv="8"/>']
                if special.get("damped_box")
                else []
            )
        )
        + f"""
  </actuator>
  <sensor>
{wrist_sensors}
  </sensor>
  <equality>
{chr(10).join(eq_xml)}
  </equality>
</mujoco>
"""
    )


def _camera_names(dual: bool) -> dict[str, str]:
    if dual:
        return {
            "overhead_rgbd": "overhead_rgbd",
            "left_wrist_rgb": "left_wrist_rgb",
            "right_wrist_rgb": "right_wrist_rgb",
        }
    return {"overhead_rgbd": "overhead_rgbd", "wrist_rgb": "wrist_rgb"}


def _add_textures(spec: Any, ood: OODConfig) -> None:
    import mujoco

    kind_list = ood.texture_choices
    for kind in kind_list:
        texture = spec.add_texture()
        texture.name = f"table_{kind}"
        texture.type = mujoco.mjtTexture.mjTEXTURE_2D
        texture.width = 128
        texture.height = 128
        texture.nchannel = 3
        texture.data = _texture_bytes(kind)
        material = spec.add_material()
        material.name = f"table_{kind}"
        material.textures = [f"table_{kind}"]
        material.texrepeat = [2.0, 2.0]
        if kind == "white_gloss":
            material.reflectance = 0.35
            material.roughness = 0.2
        if kind == "dark_gray":
            material.specular = 0.05


def _configure_ood(
    spec: Any,
    built: BuiltScene,
    *,
    seed: int,
    ood: OODConfig,
    rng: np.random.Generator,
) -> None:
    if not ood.active():
        return
    if "OOD-1" in ood.dimensions():
        for eid in built.object_body_names:
            half = built.object_half_sizes[eid]
            scaled = tuple(value * float(rng.uniform(*ood.object_scale)) for value in half)
            geom = spec.geom(f"{eid}_geom")
            geom.size = list(scaled)
    if "OOD-2" in ood.dimensions():
        for name in list(built.object_body_names):
            if not name.startswith("ood_distractor_"):
                continue
            body = spec.body(name)
            if body is not None:
                body.pos = [
                    float(rng.uniform(0.30, 0.64)),
                    float(rng.uniform(-0.24, 0.24)),
                    float(built.object_half_sizes[name][2] + 0.002),
                ]


@lru_cache(maxsize=32)
def _build_cached(scene_id: str, seed: int, ood_json: str) -> BuiltScene:
    import mujoco

    ood = OODConfig.model_validate_json(ood_json)
    dual = scene_id.startswith("S-D") or scene_id in EVERYDAY_DUAL_SCENE_IDS
    everyday = None
    if scene_id in EVERYDAY_SCENE_IDS:
        from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import everyday_geometry

        everyday = everyday_geometry(scene_id, seed)
        objects = list(everyday.object_specs)
        zones: list[SceneZoneSpec] = []
        special: dict[str, Any] = {
            "instruction": everyday.instruction,
            "variant": "laptop_open_close" if everyday.settings.close_after_open else scene_id,
        }
    else:
        objects, zones, special = _base_objects(scene_id, seed, ood)
    xml = _scene_xml(
        scene_id=scene_id,
        objects=objects,
        zones=zones,
        special=special,
        dual=dual,
        ood=ood,
        seed=seed,
        everyday=everyday,
    )
    spec = mujoco.MjSpec.from_string(xml)
    _add_textures(spec, ood)
    arm_names: tuple[ArmName, ...] = ("left", "right") if dual else ("single",)
    object_body_names = {obj.entity_id: obj.entity_id for obj in objects}
    object_geom_names = {obj.entity_id: f"{obj.entity_id}_geom" for obj in objects}
    object_half_sizes = {obj.entity_id: obj.size_m for obj in objects}
    object_masses = {obj.entity_id: obj.mass_kg for obj in objects}
    object_colors = {obj.entity_id: obj.color for obj in objects}
    zone_body_names = {zone.zone_id: f"{zone.zone_id}_geom" for zone in zones}
    scene_spec = SceneSpec(
        scene_id=scene_id,
        family="dual_arm" if dual else "single_arm",
        seed=seed,
        ood=ood,
        instruction=str(special["instruction"]),
        objects=tuple(objects),
        zones=tuple(zones),
        cameras=tuple(_camera_names(dual))
        if everyday is not None
        else _SCENE_META[scene_id]["cameras"],
        max_steps=18 if everyday is not None else int(_SCENE_META[scene_id]["max_steps"]),
        metadata={**special, "ood_dimensions": list(ood.dimensions())},
    )
    preliminary = BuiltScene(
        spec=scene_spec,
        model=None,
        arm_sites={},
        arm_joint_names={},
        arm_actuator_names={},
        gripper_actuators={},
        cam_names=_camera_names(dual),
        object_body_names=object_body_names,
        object_geom_names=object_geom_names,
        object_half_sizes=object_half_sizes,
        object_masses=object_masses,
        object_colors=object_colors,
        zone_body_names=zone_body_names,
        grasp_eq={},
        drawer_joint="drawer_joint" if special.get("drawer") else None,
        drawer_body="drawer" if special.get("drawer") else None,
        drawer_handle="drawer_handle" if special.get("drawer") else None,
        platform_joint="platform_joint" if special.get("platform") else None,
        platform_body="platform" if special.get("platform") else None,
        lid_joint="lid_joint" if special.get("damped_box") else None,
        lid_body="box_lid" if special.get("damped_box") else None,
        special=special,
    )
    if everyday is None:
        _configure_ood(
            spec,
            preliminary,
            seed=seed,
            ood=ood,
            rng=_rng_for(seed, "OOD-apply"),
        )
    model = spec.compile()
    arm_sites: dict[str, int] = {}
    arm_joint_names: dict[str, tuple[str, ...]] = {}
    arm_actuator_names: dict[str, tuple[str, ...]] = {}
    gripper_actuators: dict[str, tuple[int, int]] = {}
    for arm in arm_names:
        prefix = "" if arm == "single" else f"{arm}_"
        arm_sites[str(arm)] = model.site(f"{prefix}tcp").id
        arm_joint_names[str(arm)] = tuple(f"{prefix}joint{i}" for i in range(1, 8))
        arm_actuator_names[str(arm)] = tuple(f"{prefix}act{i}" for i in range(1, 8))
        gripper_actuators[str(arm)] = (
            model.actuator(f"{prefix}finger_left_act").id,
            model.actuator(f"{prefix}finger_right_act").id,
        )
    grasp_eq: dict[tuple[str, str], int] = {}
    for obj in objects:
        if not obj.graspable:
            continue
        for arm in arm_names:
            name = f"grasp_{obj.entity_id}_{arm}"
            eq = model.equality(name)
            if eq is not None:
                grasp_eq[(obj.entity_id, str(arm))] = eq.id
    for key, label in (
        ("drawer", "drawer"),
        ("box_lid", "lid"),
        ("support_bowl", "bowl"),
    ):
        for arm in arm_names:
            try:
                eq = model.equality(f"grasp_{label}_{arm}")
            except KeyError:
                continue
            grasp_eq[(key, str(arm))] = eq.id
    return BuiltScene(
        spec=scene_spec,
        model=model,
        arm_sites=arm_sites,
        arm_joint_names=arm_joint_names,
        arm_actuator_names=arm_actuator_names,
        gripper_actuators=gripper_actuators,
        cam_names=_camera_names(dual),
        object_body_names=object_body_names,
        object_geom_names=object_geom_names,
        object_half_sizes=object_half_sizes,
        object_masses=object_masses,
        object_colors=object_colors,
        zone_body_names=zone_body_names,
        grasp_eq=grasp_eq,
        drawer_joint=preliminary.drawer_joint,
        drawer_body=preliminary.drawer_body,
        drawer_handle=preliminary.drawer_handle,
        platform_joint=preliminary.platform_joint,
        platform_body=preliminary.platform_body,
        lid_joint=preliminary.lid_joint,
        lid_body=preliminary.lid_body,
        special=special,
        everyday=everyday,
    )


def build_scene(scene_id: str, seed: int, ood: OODConfig | None = None) -> BuiltScene:
    if scene_id not in ALL_SCENE_IDS:
        raise KeyError(f"unknown scene {scene_id!r}; expected one of {ALL_SCENE_IDS}")
    effective = ood or OODConfig()
    built = _build_cached(scene_id, seed, effective.model_dump_json())
    # Scenario disturbances may change compiled damping/contacts. Keep them episode-local.
    return replace(built, model=copy(built.model)) if built.everyday is not None else built


def scene_spec_for(scene_id: str, seed: int, ood: OODConfig | None = None) -> SceneSpec:
    return build_scene(scene_id, seed, ood).spec


def downward_quat() -> tuple[float, float, float, float]:
    return _DOWNWARD_QUAT
