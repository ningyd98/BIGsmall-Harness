from typing import Any

import pytest

from bigsmall_harness.drivers.ros2_moveit import ROS2MoveItDriver
from bigsmall_harness.envs.moveit_adapter import MoveItDryRunAdapter
from bigsmall_harness.schemas import ActionPayload


@pytest.fixture
def planner(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any] | None]:
    goals: list[dict[str, Any] | None] = []

    def plan(_adapter: MoveItDryRunAdapter, goal: dict[str, Any] | None = None) -> dict[str, Any]:
        goals.append(goal)
        return {
            "status": "MOVEIT_DRY_RUN_VALIDATED",
            "validation_claimed": True,
            "collision_validation_claimed": True,
            "moveit_error_code": 1,
            "sent_to_hardware": False,
            "direct_moveit_execute_called": False,
            "hardware_motion_observed": False,
            "trajectory_summary": {
                "point_count": 2,
                "planning_time_ms": 120.0,
                "joint_names": ["panda_joint1"],
                "joint_trajectory": [
                    {"positions": [0.0], "time_from_start_s": 0.0},
                    {"positions": [0.1], "time_from_start_s": 0.2},
                ],
            },
        }

    monkeypatch.setattr(MoveItDryRunAdapter, "_run_moveit_plan_only", plan)
    return goals


def test_dry_run_plans_requested_eef_goal(planner: list[dict[str, Any] | None]) -> None:
    driver = ROS2MoveItDriver()
    driver.connect()
    assert driver.health().stage == "dry_run"
    feedback = driver.send_command(
        ActionPayload(action_id="a", kind="eef_pose", target_pose=(0.4, 0.1, 0.5))
    )
    assert feedback.accepted
    assert planner == [{"target_pose": (0.4, 0.1, 0.5), "allowed_error_m": 0.012}]
    assert feedback.details["point_count"] == 2
    assert feedback.details["planning_time_ms"] == 120.0
    assert feedback.details["collision_validation_claimed"] is True
    assert feedback.details["joint_trajectory"][-1]["positions"] == [0.1]
    for field in ("direct_moveit_execute_called", "sent_to_hardware", "hardware_motion_observed"):
        assert feedback.details[field] is False
        assert driver.health().details[field] is False


def test_preview_preserves_current_observation(planner: list[dict[str, Any] | None]) -> None:
    driver = ROS2MoveItDriver()
    driver.connect()
    before = driver.read_observation()
    command = ActionPayload(action_id="a", kind="eef_pose", target_pose=(0.4, 0.1, 0.5))
    feedback = driver.plan_preview(command)
    assert feedback.accepted
    assert feedback.physics_steps == 0
    assert feedback.sim_time_s == before.sim_time_s
    after = driver.read_observation()
    assert after.observation_id == before.observation_id
    assert after.context_hash == before.context_hash
    assert len(planner) == 1


def test_shadow_keeps_observation_and_does_not_plan(
    planner: list[dict[str, Any] | None],
) -> None:
    driver = ROS2MoveItDriver(stage="shadow")
    assert driver.capabilities().supported_stages == ("shadow", "dry_run")
    driver.connect()
    before = driver.read_observation()
    command = ActionPayload(action_id="a", kind="eef_pose", target_pose=(0.4, 0.1, 0.5))
    feedback = driver.send_command(command)
    assert feedback.accepted and feedback.details["shadow_only"]
    assert not driver.plan_preview(command).accepted
    assert driver.read_observation().observation_id == before.observation_id
    assert planner == []


@pytest.mark.parametrize("stage", ["simulation", "supervised", "guarded_auto"])
def test_stages_with_motion_dispatch_are_unavailable(stage: Any) -> None:
    with pytest.raises(ValueError, match="dry_run"):
        ROS2MoveItDriver(stage=stage)


def test_preview_still_requires_shield_approval(planner: list[dict[str, Any] | None]) -> None:
    driver = ROS2MoveItDriver()
    driver.connect()
    feedback = driver.plan_preview(
        ActionPayload(action_id="a", kind="eef_pose", target_pose=(5.0, 0.1, 0.5))
    )
    assert feedback.error_code == "WORKSPACE_BOUND_EXCEEDED"
    assert planner == []


def test_unmapped_skill_does_not_validate_fixed_panda_goal(
    planner: list[dict[str, Any] | None],
) -> None:
    driver = ROS2MoveItDriver()
    driver.connect()
    feedback = driver.send_command(ActionPayload(action_id="a", kind="skill", skill_name="grasp"))
    assert not feedback.accepted
    assert feedback.error_code == "MOVEIT_GOAL_UNSUPPORTED"
    assert planner == []


def test_only_inprocess_driver_transport_is_supported() -> None:
    assert ROS2MoveItDriver(transport="inprocess").health().stage == "dry_run"
    with pytest.raises(ValueError, match="inprocess"):
        ROS2MoveItDriver(transport="subprocess")


def test_plan_skill_with_delta_does_not_fall_back_to_fixed_goal(
    planner: list[dict[str, Any] | None],
) -> None:
    driver = ROS2MoveItDriver()
    driver.connect()
    feedback = driver.send_command(
        ActionPayload(action_id="a", kind="skill", skill_name="PLAN", delta_pose=(0.04, 0.0, 0.0))
    )
    assert feedback.error_code == "MOVEIT_GOAL_UNSUPPORTED"
    assert planner == []


def test_preview_invalid_hardware_evidence_latches_estop(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsafe_plan(
        _adapter: MoveItDryRunAdapter, _goal: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "sent_to_hardware": False,
            "direct_moveit_execute_called": False,
            "hardware_motion_observed": True,
        }

    monkeypatch.setattr(MoveItDryRunAdapter, "_run_moveit_plan_only", unsafe_plan)
    driver = ROS2MoveItDriver()
    driver.connect()
    command = ActionPayload(action_id="a", kind="skill", skill_name="PLAN")
    feedback = driver.plan_preview(command)
    assert feedback.error_code == "HARDWARE_SAFETY_INVARIANT_VIOLATED"
    assert feedback.safety_violation
    assert driver.health().estop_active
    assert driver.send_command(command).error_code == "EMERGENCY_STOP_ENGAGED"
