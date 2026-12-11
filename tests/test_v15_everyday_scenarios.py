from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
from bigsmall_harness.envs.generalized_mujoco.scene_builder import scene_task_ids
from bigsmall_harness.schemas import scene_spec


def test_everyday_registration_preserves_core_scene_contract() -> None:
    core = scene_spec.CORE_SCENE_IDS
    single = ("S-F1", "S-F2", "S-F3")
    dual = ("S-F1b", "S-F2b", "S-F3b")
    assert len(core) == 9
    assert scene_task_ids() == core
    assert scene_spec.EVERYDAY_SINGLE_SCENE_IDS == single
    assert scene_spec.EVERYDAY_DUAL_SCENE_IDS == dual
    assert scene_spec.EVERYDAY_SCENE_IDS == (*single, *dual)
    assert (
        scene_task_ids(include_everyday=True) == scene_spec.ALL_SCENE_IDS == (*core, *single, *dual)
    )


def test_everyday_manifest_preserves_pairing_and_arm_family() -> None:
    manifest = GeneralizedMujocoAdapter().manifest()
    tasks = {task.task_id: task for task in manifest.tasks}
    for index, scene_id in enumerate(("S-F1", "S-F2", "S-F3", "S-F1b", "S-F2b", "S-F3b")):
        task = tasks[scene_id]
        first_seed = 2026128800 + index * 20
        assert task.seeds == tuple(range(first_seed, first_seed + 15))
        assert task.native["scene_family"] == (
            "dual_arm" if scene_id.endswith("b") else "single_arm"
        )
        assert len(task.instructions_by_seed) == 15


def test_pour_offline_telemetry_is_json_serializable() -> None:
    import json

    from bigsmall_harness.envs.generalized_mujoco.everyday_physics import EverydayPhysics
    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
    from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene

    runtime = SceneRuntime(build_scene("S-F2", 2026128820))
    try:
        metrics = EverydayPhysics(runtime).metrics()
        assert isinstance(metrics["kettle_returned"], bool)
        assert json.loads(json.dumps(metrics, allow_nan=False))["beads_in_kettle"] == 40
    finally:
        runtime.close()


def test_everyday_rgb_and_depth_include_the_actual_robot() -> None:
    import mujoco
    import numpy as np

    from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
    from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene

    runtime = SceneRuntime(build_scene("S-F2", 2026128820))
    try:
        camera = "overhead_rgbd"
        rendered = runtime.render_camera(camera)
        assert rendered.depth is not None
        camera_id = runtime.model.camera(camera).id
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        with mujoco.Renderer(runtime.model, height=runtime.height, width=runtime.width) as renderer:
            renderer.update_scene(runtime.data, camera=camera_id, scene_option=option)
            hidden_rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(runtime.data, camera=camera_id, scene_option=option)
            depth = renderer.render()
            hidden_depth = np.where(depth < 10.0, depth, 0.0)
        assert np.count_nonzero(np.any(rendered.rgb != hidden_rgb, axis=2)) > 100
        assert np.count_nonzero(np.abs(rendered.depth - hidden_depth) > 0.02) > 100
    finally:
        runtime.close()
