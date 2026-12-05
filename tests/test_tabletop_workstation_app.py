import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp, HitlDecision
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.perception import PerceptionPipeline
from bigsmall_harness.schemas import ActionPayload

_APP = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"
_PICK = "把目标物体搬到目标区"


@pytest.fixture
def workstation(tmp_path: Path) -> Iterator[EmbodiedApp]:
    with _start_app(tmp_path) as app:
        yield app


@pytest.fixture
def disturbed_workstation(tmp_path: Path) -> Iterator[EmbodiedApp]:
    with _start_app(tmp_path, profile=_APP.parent / "profiles/perturbation.yaml") as app:
        yield app


@contextmanager
def _start_app(
    tmp_path: Path, *, profile: Path | None = None, **options: Any
) -> Iterator[EmbodiedApp]:
    spec = AppSpec.from_yaml(_APP, profile=profile)
    spec = spec.model_copy(
        update={
            "session_root": tmp_path,
            "driver": spec.driver.model_copy(update={"kwargs": {**spec.driver.kwargs, **options}}),
        }
    )
    app = EmbodiedApp(spec)
    app.start()
    try:
        yield app
    finally:
        app.stop()


def _decide_hitl(app: EmbodiedApp, mission_id: str, *, approve: bool = True) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if requests := app.hitl.pending():
            request = requests[0]
            assert request.mission_id == mission_id
            assert request.action.skill_name == "GRASP"
            assert app.missions.get(mission_id).status == "WAITING_HITL"
            app.hitl.resolve(
                request.request_id,
                HitlDecision(decision="approve" if approve else "reject", operator_id="验收员"),
            )
            return
        if app.missions.get(mission_id).status in {"SUCCEEDED", "FAILED", "ESTOPPED"}:
            break
        time.sleep(0.01)
    pytest.fail(f"未收到抓取审批：{app.missions.get(mission_id)}")


def _events(app: EmbodiedApp, mission_id: str, kind: str) -> list[dict[str, Any]]:
    return [
        event["payload"]
        for line in app.events.events_path.read_text(encoding="utf-8").splitlines()
        if (event := json.loads(line))["type"] == kind and event["mission_id"] == mission_id
    ]


def test_tabletop_app_loads_and_moves_object_after_hitl(workstation: EmbodiedApp) -> None:
    app = workstation
    assert app.spec.driver.name == "fake_arm"
    assert app.icl is not None
    assert set(app.spec.skills) == {
        "scan_workspace",
        "locate_object",
        "approach_grasp",
        "grasp",
        "transport_and_place",
        "open_container",
        "recover_dropped_object",
    }
    for name in app.spec.skills:
        contract = app.skills.get(name).spec
        assert contract.preconditions and contract.postconditions and contract.timeout_s > 0

    state = app.motion.world_state
    assert state is not None
    initial_target = state.entities["target"].position_m
    assert not state.predicates["object_at_goal"]
    mission = app.submit_mission(_PICK)
    _decide_hitl(app, mission.mission_id)
    result = app.missions.wait(mission.mission_id, 5)
    assert result.status == "SUCCEEDED", result.steps
    assert [step["skill_name"] for step in result.steps] == [
        "scan_workspace",
        "locate_object",
        "approach_grasp",
        "grasp",
        "transport_and_place",
    ]
    observation = app.sensors.latest()
    assert observation is not None and observation.gripper_open and observation.cameras
    final_state = app.motion.world_state
    assert final_state is not None and final_state.predicates["object_at_goal"]
    assert not final_state.predicates["holding_object"]
    assert final_state.entities["target"].position_m != initial_target
    assert final_state.entities["target"].position_m == final_state.entities["goal"].position_m
    moves = [event["action"] for event in _events(app, mission.mission_id, "action_dispatch")]
    assert [move["skill_name"] for move in moves if move["kind"] not in {"observe", "hold"}] == [
        "APPROACH",
        "GRASP",
        "PLACE",
    ]
    assert all(not move["effects"] for move in moves)
    assert moves[-1]["irreversible"]


def test_tabletop_disturbance_reobserves_and_repairs_only_failed_grasp(
    disturbed_workstation: EmbodiedApp,
) -> None:
    app = disturbed_workstation
    mission = app.submit_mission(_PICK)
    for _ in range(3):
        _decide_hitl(app, mission.mission_id)
    result = app.missions.wait(mission.mission_id, 5)
    assert result.status == "SUCCEEDED", result.steps

    blocks = _events(app, mission.mission_id, "action_blocked")
    assert len(blocks) == 1 and blocks[0]["middleware"] == "consistency_gate"
    assert blocks[0]["code"] == "context_mismatch"
    frames = {
        frame["observation_id"]: frame["world_state"]["entities"]["target"]["position_m"]
        for frame in _events(app, mission.mission_id, "observation")
    }
    plans = _events(app, mission.mission_id, "g4_recovery")
    assert [plan["mode"] for plan in plans] == ["LOCAL_BOUNDED", "LOCAL_BOUNDED"]
    for plan in plans:
        assert plan["steps_to_run"] == [plan["failed_step_id"]]
        assert len(plan["preserved_steps"]) == 3
    metrics = app.motion.metrics()
    assert metrics["g3_rejections"] == 1
    assert metrics["g4"]["local_recoveries"] == 2
    assert metrics["g4"]["completed_resubmissions"] == 0
    moves = [event["action"] for event in _events(app, mission.mission_id, "action_dispatch")]
    motion = [move for move in moves if move["kind"] not in {"observe", "hold"}]
    assert [move["skill_name"] for move in motion] == [
        "APPROACH",
        "GRASP",
        "GRASP",
        "PLACE",
    ]
    stale, refreshed, retry = result.steps[3]["actions_emitted"]
    assert stale.source_observation_id not in {
        move["source_observation_id"] for move in moves if move["skill_name"] == "GRASP"
    }
    assert refreshed.source_observation_id == motion[-3]["source_observation_id"]
    assert retry.source_observation_id == motion[-2]["source_observation_id"]
    assert frames[refreshed.source_observation_id][1] - frames[stale.source_observation_id][
        1
    ] == pytest.approx(0.012, abs=0.002)


def test_tabletop_rejected_hitl_never_dispatches_grasp_or_place(workstation: EmbodiedApp) -> None:
    app = workstation
    mission = app.submit_mission(_PICK)
    _decide_hitl(app, mission.mission_id, approve=False)
    result = app.missions.wait(mission.mission_id, 5)
    assert result.status == "FAILED"
    assert result.steps[3]["metadata"]["reason"] == "HITL_REJECTED"
    moves = [event["action"] for event in _events(app, mission.mission_id, "action_dispatch")]
    assert [move["skill_name"] for move in moves if move["kind"] != "observe"] == ["APPROACH"]
    observation = app.sensors.latest()
    assert observation is not None and observation.gripper_open
    state = app.motion.world_state
    assert state is not None and not state.predicates["holding_object"]


def test_tabletop_out_of_bounds_pose_never_reaches_driver(workstation: EmbodiedApp) -> None:
    app = workstation
    before = app.sensors.latest()
    assert before is not None
    mission = app.invoke_skill("scan_workspace", {"planning_target_m": [0.05, 0, 0.4]})
    result = app.missions.wait(mission.mission_id, 5)
    assert result.status == "FAILED"
    assert result.steps[0]["metadata"]["reason"] == "WORKSPACE_BOUND_EXCEEDED"
    assert not _events(app, mission.mission_id, "action_dispatch")
    after = app.sensors.latest()
    assert after is not None and after.tcp_pose == before.tcp_pose
    assert after.sim_time_s == before.sim_time_s and not after.estop_engaged


def test_tabletop_open_and_recover_use_measured_effects(tmp_path: Path) -> None:
    with _start_app(tmp_path, slip_on_first_grasp=True) as app:
        for skill in ("open_container", "approach_grasp"):
            mission = app.invoke_skill(skill)
            assert app.missions.wait(mission.mission_id, 5).status == "SUCCEEDED"
        # Reject automatic retries so the separate recovery skill sees a dropped object.
        grasp = app.invoke_skill("grasp")
        _decide_hitl(app, grasp.mission_id)
        _decide_hitl(app, grasp.mission_id, approve=False)
        assert app.missions.wait(grasp.mission_id, 5).status == "FAILED"

        recover = app.invoke_skill("recover_dropped_object")
        _decide_hitl(app, recover.mission_id)
        result = app.missions.wait(recover.mission_id, 5)
        assert result.status == "SUCCEEDED", result.steps
        assert result.steps[0]["verified_postconditions"] == ("holding_object",)
        state = app.motion.world_state
        assert state is not None and state.predicates["container_open"]
        assert not state.predicates["target_dropped"]


def test_tabletop_scan_reads_the_workspace_without_motion(workstation: EmbodiedApp) -> None:
    app = workstation
    before = app.sensors.latest()
    assert before is not None
    result = app.run_once("扫描工作台", timeout_s=5)
    assert result.status == "SUCCEEDED"
    assert result.steps[0]["verified_postconditions"] == ("workspace_observed",)
    (move,) = _events(app, result.mission_id, "action_dispatch")
    assert move["action"]["kind"] == "observe"
    (feedback,) = _events(app, result.mission_id, "action_feedback")
    assert feedback["accepted"] and feedback["physics_steps"] == 0
    after = app.sensors.latest()
    assert after is not None and after.cameras
    assert after.tcp_pose == before.tcp_pose and after.sim_time_s == before.sim_time_s


def test_tabletop_fake_ignores_claims_of_effects_bench_accepts() -> None:
    action = ActionPayload(
        action_id="unverified",
        kind="eef_pose",
        effects=("container_open", "target_dropped", "grasp_aligned"),
    )
    for tabletop in (False, True):
        adapter = FakeManipulationAdapter(tabletop_workstation=tabletop)
        adapter.start_episode(task_id="fake_pick_place", seed=2, episode_id="tabletop")
        result = adapter.step(action)
        assert result.observation is not None
        for effect in action.effects:
            assert result.observation.active_effects.get(effect, False) is (not tabletop)


def test_tabletop_observe_is_pure_and_hold_exposes_displacement_once() -> None:
    adapter = FakeManipulationAdapter(
        tabletop_workstation=True, render_camera=True, shift_once_before_grasp_m=0.012
    )
    initial = adapter.start_episode(task_id="fake_pick_place", seed=2, episode_id="shift")
    assert initial.cameras[0].depth_float32_base64 is not None
    before = adapter.step(
        ActionPayload(
            action_id="approach", kind="eef_pose", skill_name="APPROACH", target_pose=(0.4, 0, 0.04)
        )
    ).observation
    assert before is not None
    for _ in range(10):
        assert adapter.observe() == before
    after = adapter.hold(0.05).observation
    assert after is not None and after.context_hash != before.context_hash
    observed = PerceptionPipeline().process(after)
    position = observed.entities["target"].position_m
    assert position is not None and position[1] == pytest.approx(0.012, abs=0.002)
    stationary = adapter.hold(0.05).observation
    assert stationary is not None and stationary.context_hash == after.context_hash


def test_tabletop_without_camera_cannot_observe_physically_placed_object(tmp_path: Path) -> None:
    adapter = FakeManipulationAdapter(tabletop_workstation=True)
    adapter.start_episode(task_id="fake_pick_place", seed=2, episode_id="occluded")
    for name, position in (("GRASP", (0.4, 0, 0.04)), ("PLACE", (0.4, 0.12, 0.04))):
        outcome = adapter.step(
            ActionPayload(action_id=name, kind="eef_pose", skill_name=name, target_pose=position)
        )
    assert adapter.evaluate_offline().physical_success
    observed = outcome.observation
    assert observed is not None and not observed.cameras
    assert {"online_target_center_m", "online_goal_center_m", "estimated_target_xy"}.isdisjoint(
        observed.metadata
    )
    assert {"holding_object", "object_at_goal", "target_dropped", "container_open"}.isdisjoint(
        observed.active_effects
    )
    assert not outcome.done
    world = PerceptionPipeline().process(observed)
    assert "target" not in world.entities and not world.predicates.get("object_at_goal")

    with _start_app(tmp_path, render_camera=False) as app:
        result = app.run_once(_PICK, timeout_s=5)
        assert result.status == "FAILED"
        assert all(
            move["action"]["kind"] == "observe"
            for move in _events(app, result.mission_id, "action_dispatch")
        )
