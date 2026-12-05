from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp, HitlDecision
from bigsmall_harness.drivers.compat import EnvAdapterDriver
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.middleware.consistency_gate import ConsistencyGateMiddleware
from bigsmall_harness.skills import SkillContext

_APP = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"
_PROFILES = _APP.parent / "profiles"
_PICK = "把目标物体搬到目标区"


@contextmanager
def _offline_workstation(
    tmp_path: Path, profile_name: str = "mujoco_franka"
) -> Iterator[EmbodiedApp]:
    spec = AppSpec.from_yaml(_APP, profile=_PROFILES / f"{profile_name}.yaml")
    spec = spec.model_copy(update={"models": (), "session_root": tmp_path})
    adapter = FakeManipulationAdapter(tabletop_workstation=True, render_camera=True)
    driver = EnvAdapterDriver(adapter, driver_id=spec.driver.name, seed=spec.driver.seed)
    app = EmbodiedApp(spec, driver=driver)
    app.start()
    try:
        yield app
    finally:
        app.stop()


def test_mujoco_offline_route_uses_live_target_and_goal_without_approval(tmp_path: Path) -> None:
    with _offline_workstation(tmp_path) as app:
        world = app.motion.world_state
        assert world is not None
        target = world.entities["target"].position_m
        goal = world.entities["goal"].position_m
        assert target is not None and goal is not None

        result = app.run_once(_PICK, timeout_s=5)

        assert result.status == "SUCCEEDED", result.steps
        assert [step["skill_name"] for step in result.steps] == [
            "scan_workspace",
            "locate_object",
            "approach_grasp",
            "grasp",
            "transport_and_place",
        ]
        approach, grasp, place = (step["actions_emitted"][0] for step in result.steps[2:])
        assert [action.skill_name for action in (approach, grasp, place)] == [
            "APPROACH",
            "GRASP",
            "PLACE",
        ]
        assert approach.target_pose == target
        assert grasp.target_pose == target
        assert place.target_pose == goal
        assert not app.hitl.pending()
        assert app.motion.metrics()["g4"]["completed_resubmissions"] == 0


def test_mujoco_offline_routes_observe_or_return_home_in_one_step(tmp_path: Path) -> None:
    with _offline_workstation(tmp_path) as app:
        scan = app.run_once("观察工作台", timeout_s=5)
        assert scan.status == "SUCCEEDED", scan.steps
        (scan_step,) = scan.steps
        assert scan_step["skill_name"] == "scan_workspace"
        (observe,) = scan_step["actions_emitted"]
        assert observe.kind == "observe"

        home = app.run_once("机械臂回初始位置", timeout_s=5)
        assert home.status == "SUCCEEDED", home.steps
        (home_step,) = home.steps
        assert home_step["skill_name"] == "home_arm"
        (action,) = home_step["actions_emitted"]
        assert action.kind == "skill" and action.skill_name == "HOME"


def test_mujoco_hitl_profile_waits_for_grasp_approval(tmp_path: Path) -> None:
    with _offline_workstation(tmp_path, "mujoco_franka_hitl") as app:
        mission = app.submit_mission(_PICK)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if requests := app.hitl.pending():
                break
            if app.missions.get(mission.mission_id).status in {"SUCCEEDED", "FAILED"}:
                pytest.fail("抓取结束前没有收到人工审批请求")
            time.sleep(0.01)
        else:
            pytest.fail("等待抓取审批超时")

        (request,) = requests
        assert request.mission_id == mission.mission_id
        assert request.action.skill_name == "GRASP"
        app.hitl.resolve(request.request_id, HitlDecision(decision="approve", operator_id="验收员"))
        assert app.missions.wait(mission.mission_id, 5).status == "SUCCEEDED"


def test_mujoco_profile_resolves_local_model_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BIGSMALL_OLLAMA_MODEL", "qwen3-vl-candidate:4b-instruct")
    monkeypatch.setenv("BIGSMALL_OLLAMA_BASE_URL", "http://127.0.0.1:11435")

    spec = AppSpec.from_yaml(_APP, profile=_PROFILES / "mujoco_franka.yaml")

    assert spec.planning_mode == "llm_first"
    cloud_profiles = [m for m in spec.models if m.tier == "cloud"]
    edge_profiles = [m for m in spec.models if m.tier == "edge"]
    assert len(cloud_profiles) == 1
    assert len(edge_profiles) == 1
    (edge,) = edge_profiles
    assert edge.tier == "edge" and edge.provider == "ollama"
    assert edge.model == "qwen3-vl-candidate:4b-instruct"
    assert edge.base_url == "http://127.0.0.1:11435"


@pytest.mark.parametrize("aligned", [False, True])
def test_mujoco_recovery_grasp_uses_relocalized_pose(tmp_path: Path, aligned: bool) -> None:
    with _offline_workstation(tmp_path) as app:
        observation, world = app.motion.observe()
        state = world.model_copy(
            update={
                "predicates": {
                    **world.predicates,
                    "target_dropped": True,
                    "grasp_aligned": aligned,
                }
            }
        )
        context = SkillContext(state, observation, driver_name=app.spec.driver.name)
        recover = app.skills.get("recover_dropped_object")

        assert app.skills.get("grasp").spec.fallback_skill == "recover_dropped_object"
        assert "target_dropped" in recover.spec.preconditions
        (action,) = recover.implementation(context, {})
        assert action.skill_name == "GRASP"
        assert action.target_pose == state.entities["target"].position_m
        assert action.params.get("reapproach", False) is (not aligned)


@pytest.mark.parametrize("driver_name", ["mujoco_franka", "bigsmall_franka", "bigsmall_mujoco"])
def test_mujoco_scan_rejects_user_coordinates_while_place_accepts_spatial_inputs(
    tmp_path: Path, driver_name: str
) -> None:
    with _offline_workstation(tmp_path) as app:
        observation, world = app.motion.observe()
        context = SkillContext(world, observation, driver_name=driver_name)
        scan = app.skills.get("scan_workspace")
        with pytest.raises(ValueError, match="MuJoCo"):
            tuple(scan.implementation(context, {"planning_target_m": [0.4, 0.1, 0.05]}))

        place = app.skills.get("transport_and_place")
        (action_center,) = place.implementation(context, {"anchor": "table_center"})
        assert action_center.target_pose is not None
        assert action_center.target_pose[:2] == pytest.approx((0.40, 0.0), abs=1e-4)
        assert action_center.params.get("release") is True

        (action_offset,) = place.implementation(
            context, {"anchor": "table_center", "offset_xy_m": [0.12, -0.08]}
        )
        assert action_offset.target_pose is not None
        assert action_offset.target_pose[:2] == pytest.approx((0.52, -0.08), abs=1e-4)

        with pytest.raises(ValueError, match="安全工作空间"):
            tuple(place.implementation(context, {"place_target_m": [1.2, 0.0, 0.0]}))


def test_mujoco_aligned_grasp_tolerates_partial_occlusion_within_jaw_span(tmp_path: Path) -> None:
    with _offline_workstation(tmp_path) as app:
        observation, world = app.motion.observe()
        aligned = world.model_copy(
            update={"predicates": {**world.predicates, "grasp_aligned": True}}
        )
        (grasp,) = app.skills.get("grasp").implementation(
            SkillContext(aligned, observation, driver_name=app.spec.driver.name), {}
        )
        unaligned = SkillContext(world, observation, driver_name=app.spec.driver.name)
        (recover,) = app.skills.get("recover_dropped_object").implementation(unaligned, {})

        gate = ConsistencyGateMiddleware()
        action_context = ActionContext(
            observation.episode_id,
            "grasp",
            observation,
            grasp,
            geometric_error_bound_m=0.030039,
            motion_bound_m_s=0.0,
        )

        assert gate.before_action(action_context).outcome == "ALLOW"
        assert gate.before_action(replace(action_context, action=recover)).outcome == "REJECT"
        assert (
            gate.before_action(replace(action_context, motion_bound_m_s=0.025)).outcome == "REJECT"
        )
        assert (
            gate.before_action(replace(action_context, geometric_error_bound_m=0.041)).outcome
            == "REJECT"
        )


def test_mujoco_skill_catalog_declares_closed_input_schemas(tmp_path: Path) -> None:
    with _offline_workstation(tmp_path) as app:
        for name in app.spec.skills:
            schema = app.skills.get(name).spec.input_schema
            assert schema["type"] == "object"
            assert schema["additionalProperties"] is False
            if name not in {"scan_workspace", "transport_and_place"}:
                assert schema["properties"] == {}
