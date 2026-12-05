from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from time import monotonic
from typing import Any, Literal

import pytest

from bigsmall_harness.app import EmbodiedApp
from bigsmall_harness.app.control import ActionController
from bigsmall_harness.app.events import EventBus
from bigsmall_harness.app.hitl import HitlGate
from bigsmall_harness.app.spec import AppSpec
from bigsmall_harness.core.safety import SafetyLimits
from bigsmall_harness.drivers import EnvAdapterDriver
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.perception import PerceptionPipeline, SensorBus
from bigsmall_harness.schemas import ActionPayload, ObservationPayload


def _rgbd_observation(
    time_s: float,
    *,
    target: tuple[float, float, float] = (0.39, 0.0, 0.05),
    goal: tuple[float, float, float] = (0.51, 0.12, 0.021),
    geometric_error_m: float | None = 0.0025,
    goal_geometric_error_m: float | None = None,
    valid_fraction: float = 0.95,
    sensor_status: Literal["VALID", "UNKNOWN"] = "VALID",
    holding: bool = False,
    at_goal: bool = False,
    dropped: bool = False,
) -> ObservationPayload:
    metadata: dict[str, Any] = {
        "online_target_center_m": list(target),
        "online_goal_center_m": list(goal),
        "online_valid_depth_fraction": valid_fraction,
    }
    if geometric_error_m is not None:
        metadata["online_geometric_error_bound_m"] = geometric_error_m
    if goal_geometric_error_m is not None:
        metadata["online_goal_geometric_error_bound_m"] = goal_geometric_error_m
    return ObservationPayload(
        observation_id=f"rgbd-{time_s}",
        episode_id="rgbd-episode",
        step_index=0,
        sim_time_s=time_s,
        wall_time_s=0.0,
        context_hash="rgbd-workspace",
        calibration_version="rgbd-cal-v1",
        tcp_pose=(0.355, 0.0, 0.06, 0.0, 0.0, 0.0),
        gripper_open=not holding,
        sensor_status=sensor_status,
        active_effects={
            "holding_object": holding,
            "grasp_aligned": not holding,
            "object_at_goal": at_goal,
            "target_dropped": dropped,
        },
        metadata=metadata,
    )


def test_rgbd_static_deadband_uses_target_motion_and_online_predicates() -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0))
    world = pipeline.process(
        _rgbd_observation(1.5, target=(0.393, 0.0, 0.05), goal=(0.51, 0.124, 0.021))
    )

    assert world.entities["target"].position_m == (0.393, 0.0, 0.05)
    assert world.entities["target"].velocity_m_s == pytest.approx((0.006, 0.0, 0.0))
    assert world.entities["goal"].position_m == (0.51, 0.124, 0.021)
    assert world.motion_bound_m_s == 0.0
    for predicate in ("target_visible", "target_localized", "goal_localized", "grasp_aligned"):
        assert world.predicates[predicate]


def test_rgbd_motion_reaches_g3_through_dispatch_even_on_same_timestamp(tmp_path: Path) -> None:
    frame = _rgbd_observation(1.0)

    class RGBDFrameAdapter(FakeManipulationAdapter):
        def observe(self) -> ObservationPayload:
            return frame

    driver = EnvAdapterDriver(RGBDFrameAdapter())
    driver.start_benchmark_episode(task_id="fake_pick_place", seed=0, episode_id=frame.episode_id)
    events = EventBus(tmp_path)
    controller = ActionController(
        AppSpec(),
        driver,
        SafetyLimits(),
        PerceptionPipeline(),
        SensorBus(),
        events,
        HitlGate(events),
    )
    try:
        controller.observe()
        frame = _rgbd_observation(1.5, target=(0.39, 0.0075, 0.06))
        source, world = controller.observe()
        frame = frame.model_copy(update={"observation_id": "rgbd-1.5-recapture"})
        feedback = controller.dispatch(
            ActionPayload(action_id="approach", kind="eef_pose", target_pose=(0.39, 0.0075, 0.06)),
            source,
        )
    finally:
        driver.disconnect()

    assert world.entities["target"].velocity_m_s == pytest.approx((0.0, 0.015, 0.02))
    assert world.motion_bound_m_s == pytest.approx(0.02125)
    assert not feedback.accepted
    assert feedback.error_code == "completion_bound_exceeds_tolerance"
    assert feedback.details["recovery_allowed"]
    assert controller.metrics()["g3_rejections"] == 1
    [sample] = controller.metrics()["g3_samples"]
    assert sample["bound_m"] == pytest.approx(0.02375)
    assert not any(event.type == "action_dispatch" for event in events.since(0))


def test_rgbd_depth_degradation_increases_positional_uncertainty() -> None:
    pipeline = PerceptionPipeline()
    clean = pipeline.process(_rgbd_observation(1.0, geometric_error_m=None, valid_fraction=1.0))
    degraded = pipeline.process(_rgbd_observation(1.5, geometric_error_m=None, valid_fraction=0.6))
    measured = pipeline.process(_rgbd_observation(2.0, geometric_error_m=0.008, valid_fraction=0.6))

    assert 0 < clean.geometric_error_bound_m < degraded.geometric_error_bound_m
    assert degraded.entities["target"].position_uncertainty_m == degraded.geometric_error_bound_m
    assert measured.entities["target"].position_uncertainty_m == pytest.approx(0.008)
    assert measured.geometric_error_bound_m == pytest.approx(0.008)


@pytest.mark.parametrize(
    ("goal_measurement", "expected_bound"),
    [(0.0025, 0.0025), (None, 0.114), (-0.01, 0.114)],
)
def test_rgbd_goal_uses_independently_measured_uncertainty(
    goal_measurement: float | None, expected_bound: float
) -> None:
    world = PerceptionPipeline().process(
        _rgbd_observation(
            1.0, geometric_error_m=0.114, goal_geometric_error_m=goal_measurement, holding=True
        )
    )

    assert world.entities["target"].position_uncertainty_m == pytest.approx(0.114)
    assert world.entities["goal"].position_uncertainty_m == pytest.approx(expected_bound)
    assert world.geometric_error_bound_m == pytest.approx(0.114)


def test_rgbd_lift_updates_target_velocity_without_arming_scene_motion_bound() -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0))
    lifted = _rgbd_observation(1.5, target=(0.39, 0.0, 0.17), holding=True)
    while_holding = pipeline.process(lifted)

    assert while_holding.entities["target"].velocity_m_s == pytest.approx((0.0, 0.0, 0.24))
    assert while_holding.motion_bound_m_s == 0.0
    at_goal = _rgbd_observation(2.0, target=(0.51, 0.12, 0.07), at_goal=True)
    assert pipeline.process(at_goal).motion_bound_m_s == 0.0
    assert pipeline.process(at_goal).motion_bound_m_s == 0.0


def test_rgbd_latches_a_drop_until_holding_is_recovered() -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0, holding=True))

    slip = _rgbd_observation(1.5)
    assert pipeline.process(slip).predicates["target_dropped"]
    assert pipeline.process(slip).predicates["target_dropped"]
    after_reobservation = pipeline.process(_rgbd_observation(2.0))
    assert after_reobservation.predicates["target_dropped"]
    assert after_reobservation.predicates["target_localized"]
    assert after_reobservation.predicates["hand_empty"]

    assert not pipeline.process(_rgbd_observation(2.5, holding=True)).predicates["target_dropped"]
    placed = pipeline.process(_rgbd_observation(3.0, target=(0.51, 0.12, 0.07), at_goal=True))
    assert placed.predicates["object_at_goal"]
    assert not placed.predicates["target_dropped"]


def test_rgbd_honors_a_drop_observed_during_one_action() -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0))
    assert pipeline.process(_rgbd_observation(1.5, dropped=True)).predicates["target_dropped"]
    assert pipeline.process(_rgbd_observation(2.0)).predicates["target_dropped"]


@pytest.mark.parametrize(
    "restart",
    [
        {"episode_id": "next-episode"},
        {"calibration_version": "rgbd-cal-v2"},
        {"context_hash": "reset-workspace"},
        {"sim_time_s": 0.0},
    ],
)
def test_rgbd_restart_clears_previous_velocity_and_drop(restart: dict[str, str | float]) -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0, holding=True))
    pipeline.process(_rgbd_observation(1.5, target=(0.39, 0.03, 0.05)))
    fresh = _rgbd_observation(2.0, target=(0.39, 0.08, 0.05)).model_copy(update=restart)
    world = pipeline.process(fresh)

    assert world.entities["target"].velocity_m_s == (0.0, 0.0, 0.0)
    assert world.motion_bound_m_s == 0.0
    assert not world.predicates["target_dropped"]
    following = fresh.model_copy(
        update={"sim_time_s": fresh.sim_time_s + 0.5, "observation_id": "next-frame"}
    )
    assert pipeline.process(following).motion_bound_m_s == 0.0


@pytest.mark.parametrize("includes_metadata", [True, False])
def test_rgbd_invalid_frame_breaks_velocity_pair_and_keeps_drop(includes_metadata: bool) -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0, holding=True))
    frame = _rgbd_observation(1.5, sensor_status="UNKNOWN", valid_fraction=0.2)
    if not includes_metadata:
        frame = frame.model_copy(update={"metadata": {}})
    invalid = pipeline.process(frame)

    assert "target" not in invalid.entities
    assert "goal" not in invalid.entities
    assert not invalid.predicates["target_visible"]
    assert not invalid.predicates["target_localized"]
    assert not invalid.predicates["grasp_aligned"]
    restored = pipeline.process(_rgbd_observation(2.0, target=(0.39, 0.08, 0.05)))
    assert restored.predicates["target_localized"]
    assert restored.predicates["target_dropped"]
    assert restored.entities["target"].velocity_m_s == (0.0, 0.0, 0.0)
    assert restored.motion_bound_m_s == 0.0


def test_rgbd_malformed_measurements_do_not_create_localized_entities() -> None:
    observation = _rgbd_observation(1.0, valid_fraction=0.6).model_copy(
        update={
            "metadata": {
                "online_target_center_m": [1 << 1025, 0, 0],
                "online_goal_center_m": [False, 0, 0],
                "online_geometric_error_bound_m": -0.5,
                "online_valid_depth_fraction": 0.6,
            }
        }
    )
    pipeline = PerceptionPipeline()
    world = pipeline.process(observation)

    assert not world.entities
    assert not world.predicates["target_localized"]
    assert not world.predicates["goal_localized"]
    assert (
        world.geometric_error_bound_m
        > pipeline.process(_rgbd_observation(2.0)).geometric_error_bound_m
    )


def test_rgbd_tiny_capture_interval_does_not_amplify_position_noise() -> None:
    pipeline = PerceptionPipeline()
    pipeline.process(_rgbd_observation(1.0))
    world = pipeline.process(_rgbd_observation(1.00005, target=(0.39, 0.0001, 0.05)))

    assert world.entities["target"].velocity_m_s == (0.0, 0.0, 0.0)
    assert world.motion_bound_m_s == 0.0


@pytest.fixture
def mujoco_workstation(tmp_path: Path) -> Iterator[EmbodiedApp]:
    root = Path(__file__).parents[1]
    if not (root.parent / "BIGsmall" / ".venv/bin/python").is_file():
        pytest.skip("没有同级 BIGsmall 的 MuJoCo EGL 运行时")
    sample = root / "apps/tabletop_arm_workstation"
    spec = AppSpec.from_yaml(sample / "app.yaml", profile=sample / "profiles/mujoco_franka.yaml")
    spec = spec.model_copy(update={"session_root": tmp_path, "planning_mode": "routes_only"})
    app = EmbodiedApp(spec, source_path=sample / "app.yaml")
    app.start()
    try:
        yield app
    finally:
        app.stop()


@pytest.mark.bigsmall_mujoco
@pytest.mark.parametrize("slip", [False, True])
def test_egl_workstation_five_step_pick_place_and_grasp_recovery(
    mujoco_workstation: EmbodiedApp, slip: bool
) -> None:
    app = mujoco_workstation
    driver = app.driver
    assert isinstance(driver, EnvAdapterDriver)
    started = monotonic()
    if slip:
        assert (
            driver.query("inject_fault", {"fault_type": "OBJECT_SLIP", "parameters": {}})["applied"]
            is True
        )
    mission = app.run_once("把目标物体搬到目标区", timeout_s=90)
    assert mission.status == "SUCCEEDED", mission.detail
    assert len(mission.steps) == 5
    assert all(step["status"] == "SUCCEEDED" for step in mission.steps)
    ledger = app.motion.metrics()["g4"]
    assert ledger["completed_resubmissions"] == 0
    assert ledger["local_recoveries"] == int(slip)
    events = app.events.since(0)
    if slip:
        assert any(
            e.type == "action_feedback" and e.payload.get("error_code") == "GRASP_SLIP"
            for e in events
        )
        assert mission.steps[3]["metadata"]["reason"] == "VERIFIED_BY_FALLBACK"
    assert not any(e.type == "safety_blocked" for e in events)
    assert all(not e.payload.get("safety_violation") for e in events if e.type == "action_feedback")
    online = app.motion.world_state
    assert online is not None and online.predicates["object_at_goal"]
    physical = driver._finish_benchmark_episode()
    assert physical.physical_success and not physical.safety_violation, physical
    print(
        json.dumps(
            {
                "实测": "滑脱恢复" if slip else "五步搬运",
                "任务": mission.mission_id,
                "墙钟秒": round(monotonic() - started, 3),
                "物理成功": physical.physical_success,
                "仿真秒": physical.native_metrics["sim_time_s"],
                "物体距目标区中心米": physical.native_metrics["goal_distance_m"],
                "G4 局部恢复": ledger["local_recoveries"],
                "已提交动作重发": ledger["completed_resubmissions"],
            },
            ensure_ascii=False,
        )
    )


@pytest.mark.bigsmall_mujoco
def test_egl_target_motion_uses_online_rgbd_to_stop_and_reobserve(
    mujoco_workstation: EmbodiedApp,
) -> None:
    app = mujoco_workstation
    original_clock = app.motion.observe()[0].sim_time_s
    scan = app.run_once("扫描工作台", timeout_s=10)
    assert scan.status == "SUCCEEDED"
    source, before = app.motion.observe()
    assert source.sim_time_s > original_clock
    original_target = before.entities["target"].position_m
    assert original_target is not None
    assert (
        app.driver.query(
            "inject_fault",
            {
                "fault_type": "TARGET_MOTION",
                "parameters": {"speed_m_s": 0.025, "direction_y": 1.0, "duration_s": 0.4},
            },
        )["applied"]
        is True
    )
    hold = ActionPayload(action_id="advance-disturbance", kind="hold", hold_duration_s=0.36)
    assert app.motion.dispatch(hold, source).accepted
    moving_obs, moving = app.motion.observe()
    velocity = moving.entities["target"].velocity_m_s
    assert velocity is not None and velocity[1] > 0.008
    assert moving.motion_bound_m_s > 0
    command = ActionPayload(
        action_id="stale-approach",
        kind="eef_pose",
        skill_name="APPROACH",
        target_object="target",
        target_pose=original_target,
        expected_duration_s=6,
    )
    blocked = app.motion.dispatch(command, source)
    assert not blocked.accepted and blocked.error_code == "completion_bound_exceeds_tolerance"
    assert app.motion.metrics()["g3_rejections"] == 1
    assert app.motion.dispatch(
        hold.model_copy(update={"hold_duration_s": 1.0}), moving_obs
    ).accepted
    settled_obs, settled = app.motion.observe()
    position = settled.entities["target"].position_m
    assert position is not None and position != original_target
    updated = command.model_copy(
        update={"action_id": "refreshed-approach", "target_pose": position}
    )
    assert app.motion.dispatch(updated, settled_obs).accepted
    print(
        json.dumps(
            {
                "实测": "真实外力推动",
                "在线速度米每秒": velocity,
                "运动上界米每秒": moving.motion_bound_m_s,
                "G3 拦截": app.motion.metrics()["g3_rejections"],
                "更新观测": settled_obs.observation_id,
            },
            ensure_ascii=False,
        )
    )
