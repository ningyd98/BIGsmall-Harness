"""Stage 1：Core 9 场景编译、四维 OOD 配对与三视角渲染。"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")

from bigsmall_harness.envs.generalized_mujoco.scene_builder import (  # noqa: E402
    build_scene,
    scene_task_ids,
)
from bigsmall_harness.schemas.scene_spec import CORE_SCENE_IDS, OODConfig  # noqa: E402

SEED = 2026128100


def test_core9_ids_are_six_single_plus_three_dual() -> None:
    assert len(CORE_SCENE_IDS) == 9
    assert len(scene_task_ids()) == 9
    assert sum(1 for scene in CORE_SCENE_IDS if scene.startswith("S-D")) == 3


@pytest.mark.parametrize("scene_id", CORE_SCENE_IDS)
def test_scene_compiles_with_required_cameras(scene_id: str) -> None:
    built = build_scene(scene_id, SEED)
    expected = 3 if scene_id.startswith("S-D") else 2
    assert built.model.ncam >= expected
    camera_names = {built.model.camera(i).name for i in range(built.model.ncam)}
    assert "overhead_rgbd" in camera_names
    if scene_id.startswith("S-D"):
        assert {"left_wrist_rgb", "right_wrist_rgb"} <= camera_names
        assert set(built.arm_sites) == {"left", "right"}
    else:
        assert "wrist_rgb" in camera_names
        assert set(built.arm_sites) == {"single"}


def test_ood_is_deterministic_and_adds_distractors() -> None:
    clean = build_scene("S-A1", SEED)
    clean_again = build_scene("S-A1", SEED)
    ood_a = build_scene("S-A1", SEED, OODConfig(mode="ALL"))
    ood_b = build_scene("S-A1", SEED, OODConfig(mode="ALL"))
    assert clean.spec.model_dump_json() == clean_again.spec.model_dump_json()
    assert ood_a.spec.model_dump_json() == ood_b.spec.model_dump_json()
    assert len(ood_a.spec.objects) > len(clean.spec.objects)
    assert "OOD-4" in ood_a.spec.metadata["ood_dimensions"]
    other_seed = build_scene("S-A1", SEED + 1, OODConfig(mode="ALL"))
    assert other_seed.spec.model_dump_json() != ood_a.spec.model_dump_json()


def test_dual_handover_has_rod_and_two_arm_sites() -> None:
    built = build_scene("S-D3", SEED)
    assert "handover_rod" in built.object_body_names
    left = built.model.site(built.arm_sites["left"]).id
    right = built.model.site(built.arm_sites["right"]).id
    assert left != right
    assert built.special["handover"] is True


def test_overhead_egl_render_is_non_degenerate() -> None:
    built = build_scene("S-A1", SEED)
    data = mujoco.MjData(built.model)
    mujoco.mj_forward(built.model, data)
    renderer = mujoco.Renderer(built.model, height=288, width=384)
    try:
        renderer.update_scene(data, camera=built.cam_names["overhead_rgbd"])
        frame = renderer.render()
    finally:
        renderer.close()
    assert frame.shape == (288, 384, 3)
    assert frame.std() > 8.0
