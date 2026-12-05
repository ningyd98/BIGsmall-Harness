from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from bigsmall_harness.app import EmbodiedApp
from bigsmall_harness.app.mission import MissionControl
from bigsmall_harness.app.spec import AppSpec, DriverSpec, PerceptionSpec
from bigsmall_harness.core.network import NetworkSchedule
from bigsmall_harness.middleware.world_clock import WorldClockMiddleware
from bigsmall_harness.replay.session_replay import reproduce_session
from bigsmall_harness.schemas import ActionPayload, StepFeedback


def test_network_reconfiguration_reaches_next_hold_and_preserves_pause() -> None:
    calls: list[float] = []

    class Transport:
        def hold(self, episode_id: str, duration_s: float) -> StepFeedback:
            calls.append(duration_s)
            return StepFeedback(accepted=True, sim_time_s=duration_s)

    clock = WorldClockMiddleware(
        network_schedule=NetworkSchedule(schedule_id="test", rtt_ms=0, jitter_fraction=0, seed=5)
    )

    def account() -> float:
        result, _ = clock.advance_for_remote_call(
            Transport(), episode_id="episode", sent_bytes=0, received_bytes=0, inference_wall_s=0.1
        )
        return result.network_wait_s

    assert account() == 0
    clock.configure_network(rtt_ms=300, loss_rate=0.2)
    clock.configure_network(loss_rate=0)
    assert account() == 0.3
    clock.configure_network(pause=True)
    assert account() == 0.3
    assert calls == pytest.approx([0.1, 0.4])


def test_reset_refreshes_same_seed_frame_and_preserves_estop(tmp_path: Path) -> None:
    app = EmbodiedApp(
        AppSpec(driver=DriverSpec(kwargs={"render_camera": True}), session_root=tmp_path)
    )
    app.start()
    try:
        frame_seq = app.state()["cameras"][0]["frame_seq"]
        app.motion.record_g4({"committed_steps": ["old"]})
        app.apply_simulation_faults({"network_rtt_ms": 300, "network_loss_rate": 0.1})
        app.trigger_estop("测试急停")
        response = app.reset_simulation({"seed": 0})
        assert response["seed"] == 0
        assert response["frame_seq"] > frame_seq
        assert app.motion.metrics()["g4"]["committed_steps"] == []
        assert app.simulation_faults()["history"] == []
        assert app.simulation_faults()["network_rtt_ms"] == 0
        assert app.driver.health().estop_active
        assert (observation := app.sensors.latest()) is not None and observation.estop_engaged
        camera_events = [e for e in app.events.since(0) if e.type == "camera_frame_updated"]
        assert camera_events[-1].payload["phase"] == "scene_reset"
        assert camera_events[-1].payload["frame_seq"] == response["frame_seq"]
    finally:
        app.stop()


def test_fake_motion_uses_changed_rgbd_frames_and_never_exposes_injection(tmp_path: Path) -> None:
    app = EmbodiedApp(
        AppSpec(
            driver=DriverSpec(kwargs={"tabletop_workstation": True, "render_camera": True}),
            session_root=tmp_path,
        )
    )
    app.start()
    try:
        source, before = app.motion.observe()
        motion = {"speed_m_s": 0.03, "direction_y": -1, "duration_s": 0.5}
        app.apply_simulation_faults({"fault_type": "TARGET_MOTION", "parameters": motion})
        assert app.motion.observe()[1] == before
        feedback = app.motion.dispatch(
            ActionPayload(action_id="advance", kind="hold", hold_duration_s=0.5), source
        )
        assert feedback.accepted
        _, after = app.motion.observe()
        assert after.entities["target"].velocity_m_s[1] == pytest.approx(-0.03, abs=0.005)
        assert "TARGET_MOTION" not in after.model_dump_json()
        assert "speed_m_s" not in after.model_dump_json()
        assert (sample := app.sensors.latest()) is not None
        assert "fault_type" not in sample.model_dump_json()
        assert app.simulation_faults()["history"][-1]["parameters"] == motion
        frames = [e.payload for e in app.events.since(0) if e.type == "camera_frame_updated"]
        assert [e["phase"] for e in frames[-2:]] == ["before_action", "after_action"]
        assert frames[-2]["frame_seq"] < frames[-1]["frame_seq"]
    finally:
        app.stop()


def test_pause_mid_capture_releases_simulator_for_operator_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = EmbodiedApp(AppSpec(session_root=tmp_path))
    app.start()
    captured, release = Event(), Event()
    original = app.motion.observe

    def observe(mission_id: str | None = None, *, phase: str = "observed"):
        result = original(mission_id, phase=phase)
        if phase == "before_action" and not captured.is_set():
            captured.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(app.motion, "observe", observe)
    try:
        record = app.submit_mission("保持姿态")
        with ThreadPoolExecutor() as executor:
            try:
                assert captured.wait(5)
                app.missions.pause(record.mission_id)
                release.set()
                settings = executor.submit(app.apply_simulation_faults, {"network_rtt_ms": 300})
                assert settings.result(timeout=2)["network_rtt_ms"] == 300
                assert not any(e.type == "action_dispatch" for e in app.events.since(0))
            finally:
                release.set()
                app.missions.resume(record.mission_id)
        assert app.missions.wait(record.mission_id, 5).status == "SUCCEEDED"
    finally:
        app.stop()


@pytest.mark.parametrize("disturbed", [False, True])
def test_simulation_replay_uses_recorded_seed_or_requests_read_only(
    tmp_path: Path, disturbed: bool
) -> None:
    app = EmbodiedApp(AppSpec(session_root=tmp_path / "source"))
    try:
        assert app.run_once("保持姿态", timeout_s=5).status == "SUCCEEDED"
        if disturbed:
            app.apply_simulation_faults({"network_rtt_ms": 300})
        assert app.reset_simulation({"seed": 2})["seed"] == 2
        assert app.run_once("保持姿态", timeout_s=5).status == "SUCCEEDED"
    finally:
        app.stop()
    if disturbed:
        with pytest.raises(ValueError, match="只读回放"):
            reproduce_session(app.events.session_dir, tmp_path / "replay")
    else:
        result = reproduce_session(app.events.session_dir, tmp_path / "replay")
        assert [mission["status"] for mission in result["missions"]] == ["SUCCEEDED", "SUCCEEDED"]
        evidence = (Path(result["session_dir"]) / "events.jsonl").read_text(encoding="utf-8")
        assert '"type":"scene_reset"' in evidence
        assert '"seed":2' in evidence


def test_target_refresh_never_discards_a_hold_safety_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = EmbodiedApp(
        AppSpec(perception=PerceptionSpec(motion_bound_m_s=0.025), session_root=tmp_path)
    )
    app.start()
    try:
        source, _ = app.motion.observe()
        previous = StepFeedback(
            accepted=False,
            error_code="completion_bound_exceeds_tolerance",
            sim_time_s=source.sim_time_s,
            observation=source,
            details={"recovery_allowed": True},
        )
        hold = StepFeedback(
            accepted=False,
            safety_violation=True,
            error_code="ESTOPPED",
            sim_time_s=source.sim_time_s,
            details={"recovery_allowed": True},
        )
        monkeypatch.setattr(app.motion, "dispatch", lambda *args, **kwargs: hold)
        result = app.motion.refresh_moving_target(
            previous, MissionControl(app.missions, "测试", Event())
        )
        assert result.safety_violation
        assert result.error_code == "ESTOPPED"
        assert result.details["recovery_allowed"] is False
    finally:
        app.stop()
