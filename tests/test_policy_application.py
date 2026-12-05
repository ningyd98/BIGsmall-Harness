import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.app.events import read_session_events
from bigsmall_harness.drivers import DriverRegistry
from bigsmall_harness.models import ModelGateway
from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillContext, SkillRegistry, skill


def test_registry_exposes_locked_hardware_and_plan_only_moveit() -> None:
    registry = DriverRegistry()
    for name in ("franka_fci", "ur_rtde", "piper_can", "lerobot_so100", "ros2_moveit"):
        driver = registry.create(name)
        assert driver.health().stage == "dry_run"
        assert driver.health().details["sent_to_hardware"] is False
        assert driver.capabilities().driver_id == name


@skill(name="servo_target", description="接近给定在线子目标")
def _servo_target(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    assert context.fast_policy is not None
    yield ActionPayload(
        action_id="servo",
        kind="skill",
        target_pose=inputs["target_pose"],
        params={"fast_policy": "接近控制"},
    )


@pytest.mark.parametrize(("target_x", "status"), [(0.36, "SUCCEEDED"), (1.2, "FAILED")])
def test_skill_fast_loop_uses_studio_motion_guard(
    tmp_path: Path, target_x: float, status: str
) -> None:
    registry = SkillRegistry()
    registry.register(_servo_target)
    spec = AppSpec.model_validate(
        {
            "session_root": tmp_path,
            "skills": ["servo_target"],
            "policies": [
                {"name": "visual_servo", "policy_id": "接近控制", "fast_hz": 20, "max_steps": 10}
            ],
        }
    )
    app = EmbodiedApp(spec, skills=registry)
    app.start()
    try:
        mission = app.invoke_skill("servo_target", {"target_pose": [target_x, 0, 0.35]})
        result = app.missions.wait(mission.mission_id, 4)
        assert result.status == status
        entry = app.policy_status()[0]
        assert entry["fast_hz"] == 20
        if status == "SUCCEEDED":
            assert entry["metrics"]["fast_steps"] >= 1
            dispatched = [
                event
                for event in read_session_events(app.events.session_dir / "events.jsonl")
                if event.type == "action_dispatch" and event.mission_id == mission.mission_id
            ]
            assert dispatched and {event.payload["skill_step_id"] for event in dispatched} == {
                "debug"
            }
        else:
            assert entry["metrics"] is None
        obs = app.sensors.latest()
        assert obs is not None
        if status == "SUCCEEDED":
            assert obs.tcp_pose[0] == pytest.approx(0.36, abs=0.005)
        else:
            assert obs.tcp_pose[0] == pytest.approx(0.35)
    finally:
        app.stop()


def test_slow_model_revises_goal_during_fast_servo(tmp_path: Path) -> None:
    registry = SkillRegistry()
    registry.register(_servo_target)
    spec = AppSpec.model_validate(
        {
            "session_root": tmp_path,
            "skills": ["servo_target"],
            "middleware": {"max_cloud_calls": 0},
            "models": [
                {
                    "tier": "edge",
                    "provider": "openai_compatible",
                    "base_url": "http://model.test/v1",
                    "model": "edge-vision",
                }
            ],
            "policies": [
                {
                    "name": "visual_servo",
                    "policy_id": "接近控制",
                    "slow_hz": 2,
                    "options": {"max_delta_m": 0.01},
                    "max_steps": 80,
                }
            ],
        }
    )
    calls: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        goal = {"subgoal": "重新定位后的安全位置", "target_pose": [0.46, 0.0, 0.35]}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(goal)}}],
                "usage": {"total_tokens": 17},
            },
        )

    app = EmbodiedApp(spec, skills=registry)
    app.models = ModelGateway(spec.models, transport=httpx.MockTransport(respond))
    app.start()
    try:
        mission = app.invoke_skill("servo_target", {"target_pose": [0.64, 0, 0.35]})
        result = app.missions.wait(mission.mission_id, 5)
        assert result.status == "SUCCEEDED", result.detail
        assert calls[0]["messages"][1]["content"][1]["type"] == "image_url"
        obs = app.sensors.latest()
        assert obs is not None
        assert obs.tcp_pose[0] == pytest.approx(0.46, abs=0.005)
        assert app.motion.metrics()["scheduler"]["tokens"] >= 17
    finally:
        app.stop()


def test_fast_goal_cannot_relabel_an_outdated_skill_observation(tmp_path: Path) -> None:
    app = EmbodiedApp(AppSpec.model_validate({"session_root": tmp_path}))
    app.start()
    try:
        source = app.sensors.latest()
        assert source is not None
        outdated = source.model_copy(update={"context_hash": "scene-before-disturbance"})
        action = ActionPayload(action_id="goal", kind="skill", target_pose=(0.36, 0, 0.35))
        result = app.motion.preview_goal(action, outdated, "test")
        assert result is not None
        assert not result.accepted and result.details["recovery_allowed"] is True
    finally:
        app.stop()
