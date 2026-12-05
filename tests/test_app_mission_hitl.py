import json
import time
from pathlib import Path

import pytest


def _wait_for_hitl(app):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        requests = app.hitl.pending()
        if requests:
            return requests[0]
        time.sleep(0.01)
    pytest.fail("未收到人工审批请求")


def test_hitl_blocks_execution_and_records_decision(tmp_path: Path) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp, HitlDecision

    spec = AppSpec.model_validate(
        {
            "session_root": tmp_path,
            "hitl": {"require_all_actions": True, "timeout_s": 2},
        }
    )
    app = EmbodiedApp(spec)
    app.start()
    try:
        record = app.submit_mission("保持姿态")
        request = _wait_for_hitl(app)
        assert request.mission_id == record.mission_id
        assert app.missions.get(record.mission_id).status == "WAITING_HITL"
        assert app.sensors.latest().sim_time_s == 0
        app.hitl.resolve(request.request_id, HitlDecision(decision="approve", operator_id="测试员"))
        assert app.missions.wait(record.mission_id, 3).status == "SUCCEEDED"
        assert app.sensors.latest().sim_time_s == 0.1

        record = app.submit_mission("保持姿态")
        request = _wait_for_hitl(app)
        app.hitl.resolve(request.request_id, HitlDecision(decision="reject", operator_id="测试员"))
        assert app.missions.wait(record.mission_id, 3).status == "FAILED"
        assert app.sensors.latest().sim_time_s == 0.1
        events = [json.loads(line) for line in app.events.events_path.read_text().splitlines()]
        assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
        assert {"hitl_requested", "hitl_resolved", "action_feedback"} <= {
            event["type"] for event in events
        }
    finally:
        app.stop()


def test_estop_interrupts_wait_and_manual_jog_stays_behind_shield(tmp_path: Path) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp

    app = EmbodiedApp(
        AppSpec.model_validate(
            {
                "session_root": tmp_path,
                "hitl": {"require_all_actions": True, "timeout_s": 2},
            }
        )
    )
    app.start()
    try:
        record = app.submit_mission("保持姿态")
        _wait_for_hitl(app)
        app.trigger_estop("联调急停")
        assert app.missions.wait(record.mission_id, 3).status == "ESTOPPED"
        assert app.driver.health().estop_active
        assert not app.manual_jog((0.01, 0, 0)).accepted
        app.reset_estop("测试员")
        assert app.manual_jog((0.01, 0, 0)).error_code == "HITL_REQUIRED"
    finally:
        app.stop()


def test_manual_jog_blocks_projected_workspace_violations(tmp_path: Path) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp

    app = EmbodiedApp(AppSpec.model_validate({"session_root": tmp_path}))
    app.start()
    try:
        before = app.sensors.latest()
        result = app.manual_jog((0.8, 0, 0))
        assert not result.accepted
        assert result.error_code in {"DELTA_STEP_EXCEEDS_LIMIT", "WORKSPACE_BOUND_EXCEEDED"}
        assert app.sensors.latest().tcp_pose == before.tcp_pose
        assert app.manual_jog((0.24, 0, 0)).accepted
        assert app.manual_jog((0.24, 0, 0)).error_code == "WORKSPACE_BOUND_EXCEEDED"
    finally:
        app.stop()


def test_stage_promotion_requires_more_than_a_driver_report(tmp_path: Path) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp
    from bigsmall_harness.drivers import DriverHealth, DriverRegistry

    driver = DriverRegistry().create("fake_arm")
    driver.health = lambda: DriverHealth(
        connected=True, stage="guarded_auto", clock_domain="SIM_TIME_V1"
    )
    app = EmbodiedApp(
        AppSpec.model_validate({"session_root": tmp_path, "stage": "guarded_auto"}), driver=driver
    )
    with pytest.raises(ValueError, match="SIM_TIME_V1"):
        app.start()


def test_scaffold_runs_without_optional_camera_or_model_dependencies(tmp_path: Path) -> None:
    from bigsmall_harness.cli import main

    project = tmp_path / "demo"
    assert main(["init", str(project), "--template", "arm-workstation"]) == 0
    for required in ("app.yaml", "skills.py", "README.md", "tests/test_app.py"):
        assert (project / required).is_file()
    assert main(["app", "run", "--app", str(project / "app.yaml"), "保持姿态"]) == 0


def test_profile_can_replace_driver_without_retaining_previous_backend_options(
    tmp_path: Path,
) -> None:
    from bigsmall_harness.app import AppSpec

    app = tmp_path / "app.yaml"
    app.write_text(
        "driver:\n  name: fake_arm\n  task_id: fake_pick_place\n  kwargs: {render_camera: true}\n"
    )
    profile = tmp_path / "libero.yaml"
    profile.write_text("driver:\n  name: libero\n  kwargs: {suite: libero_spatial}\n")
    spec = AppSpec.from_yaml(app, profile=profile)
    assert spec.driver.name == "libero"
    assert spec.driver.task_id is None
    assert spec.driver.kwargs == {"suite": "libero_spatial"}


def test_approval_can_advance_an_explicit_simulation_hold_before_dispatch(tmp_path: Path) -> None:
    from bigsmall_harness.app import AppSpec, EmbodiedApp, HitlDecision

    app = EmbodiedApp(
        AppSpec.model_validate(
            {
                "session_root": tmp_path,
                "hitl": {"require_all_actions": True, "timeout_s": 2},
                "middleware": {"approval_simulation_hold_s": 0.05},
            }
        )
    )
    app.start()
    try:
        mission = app.submit_mission("保持姿态")
        pending = _wait_for_hitl(app)
        assert app.sensors.latest().sim_time_s == 0
        app.hitl.resolve(pending.request_id, HitlDecision(decision="approve"))
        assert app.missions.wait(mission.mission_id, 3).status == "SUCCEEDED"
        assert app.sensors.latest().sim_time_s == 0.15
        events = [json.loads(line) for line in app.events.events_path.read_text().splitlines()]
        actions = [
            event["payload"]["action"] for event in events if event["type"] == "action_dispatch"
        ]
        assert [action["hold_duration_s"] for action in actions] == [0.05, 0.1]
    finally:
        app.stop()
