"""Core 9 泛化场景使用的高层技能目录（供 Studio 与规划器共享）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeneralizedSkill:
    name: str
    scene_ids: tuple[str, ...]
    description: str
    params: tuple[str, ...] = ()
    reversible: bool = True


GENERALIZED_SKILLS: tuple[GeneralizedSkill, ...] = (
    GeneralizedSkill("SCAN", ("*",), "刷新三视角在线观测", ()),
    GeneralizedSkill("PICK", ("*",), "按在线颜色/实体抓取物体", ("color", "entity_id")),
    GeneralizedSkill("PLACE", ("*",), "把持物放入目标区域", ("zone_id", "zone_color")),
    GeneralizedSkill(
        "STACK",
        ("S-A1",),
        "把持物堆叠到支撑物上方",
        ("color", "zone_id", "stack_on"),
        reversible=False,
    ),
    GeneralizedSkill("OPEN_DRAWER", ("S-B1",), "拉开高阻尼抽屉", ()),
    GeneralizedSkill("CLOSE_DRAWER", ("S-B1",), "释放抽屉并等待缓闭", ()),
    GeneralizedSkill("TRACK_PICK", ("S-C1",), "10–20 Hz 动态视觉伺服截取", ("color",)),
    GeneralizedSkill("OPEN_LID", ("S-C2",), "打开阻尼盒盖", ()),
    GeneralizedSkill("CLOSE_LID", ("S-C2",), "关闭阻尼盒盖", ()),
    GeneralizedSkill("REINSTRUCT", ("S-A3",), "接收中途改口并保留已完成账本", ("instruction",)),
    GeneralizedSkill("ABSTAIN", ("S-A3",), "视觉可观测不可解时拒答", ()),
    GeneralizedSkill("HANDOVER", ("S-D3",), "双臂中央 MOKA 交接", ("from_arm", "to_arm")),
    GeneralizedSkill("HOLD_SUPPORT", ("S-D2",), "持续维护型稳持不变量", ("object_id",)),
    GeneralizedSkill("BIMANUAL_PLACE", ("S-D1", "S-D2"), "双臂并行/协同放置", ("arm", "zone_id")),
)


def skills_for_scene(scene_id: str) -> tuple[GeneralizedSkill, ...]:
    return tuple(
        skill
        for skill in GENERALIZED_SKILLS
        if "*" in skill.scene_ids or scene_id in skill.scene_ids
    )


def skill_names() -> tuple[str, ...]:
    return tuple(skill.name for skill in GENERALIZED_SKILLS)
