from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from bigsmall_harness.core.safety import SafetyLimits
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.protocols import SubprocessBenchmarkHost
from bigsmall_harness.schemas import ActionPayload, StepFeedback


def test_realtime_clock_uses_monotonic_elapsed_time() -> None:
    from bigsmall_harness.core.clock import RealtimeClock

    anchor = datetime(2026, 12, 5, tzinfo=UTC)
    samples = iter((50.0, 50.25, 51.0))
    clock = RealtimeClock(monotonic=lambda: next(samples), utc_anchor=anchor)
    assert clock.domain == "MONO_REALTIME_V1"
    assert clock.now_s() == 50.25
    assert clock.now_utc() == anchor + timedelta(seconds=1)


def test_only_monotonic_realtime_is_admitted_at_hardware_entry() -> None:
    from bigsmall_harness.core.clock import ensure_hardware_clock_domain

    for domain in ("SIM_TIME_V1", "WALL_TIME_V1"):
        with pytest.raises(ValueError, match=domain):
            ensure_hardware_clock_domain(domain)
    ensure_hardware_clock_domain("MONO_REALTIME_V1")


def test_release_stage_access_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    from bigsmall_harness.core.safety import HardwareUnlockToken, StagePromotionValidator

    validate = StagePromotionValidator.validate
    limits = SafetyLimits()
    assert validate("simulation", "SIM_TIME_V1", limits).hardware_execution_gate == "LOCKED"
    assert validate("shadow", "MONO_REALTIME_V1", limits).shadow_only
    assert not validate("dry_run", "WALL_TIME_V1", limits).sent_to_hardware

    unlocked = SafetyLimits(hardware_execution_gate="UNLOCKED", real_motion_dispatch_enabled=True)
    token_data = {
        "calibration_sha256": "a" * 64,
        "estop_watchdog_ms": 500,
        "operator_id": "操作者",
        "confirmed_at_utc": datetime(2026, 12, 5, tzinfo=UTC),
        "env_unlock_ack": True,
    }
    with pytest.raises(ValidationError):
        HardwareUnlockToken.model_validate({**token_data, "calibration_sha256": ""})
    token = HardwareUnlockToken.model_validate(token_data)
    with pytest.raises(ValidationError):
        token.operator_id = "替换操作者"

    monkeypatch.delenv("BIGSMALL_ALLOW_REAL_HARDWARE", raising=False)
    with pytest.raises(ValueError, match="LOCKED"):
        validate("supervised", "MONO_REALTIME_V1", unlocked, token)
    monkeypatch.setenv("BIGSMALL_ALLOW_REAL_HARDWARE", "true")
    with pytest.raises(ValueError, match="LOCKED"):
        validate("supervised", "MONO_REALTIME_V1", unlocked)
    with pytest.raises(ValueError, match="LOCKED"):
        validate("supervised", "MONO_REALTIME_V1", limits, token)
    with pytest.raises(ValueError, match="SIM_TIME_V1"):
        validate("supervised", "SIM_TIME_V1", unlocked, token)
    assert validate("supervised", "MONO_REALTIME_V1", unlocked, token).requires_hitl
    assert validate(
        "guarded_auto", "MONO_REALTIME_V1", unlocked, token
    ).real_motion_dispatch_enabled
    with pytest.raises(ValueError, match="500"):
        validate(
            "guarded_auto",
            "MONO_REALTIME_V1",
            unlocked,
            HardwareUnlockToken.model_validate({**token_data, "estop_watchdog_ms": 501}),
        )


def test_adapter_driver_round_trip_and_estop() -> None:
    from bigsmall_harness.drivers.compat import DriverBenchmarkAdapter, EnvAdapterDriver

    underlying = FakeManipulationAdapter(target_drift_m_s=0.02)
    driver = EnvAdapterDriver(underlying)
    bench = DriverBenchmarkAdapter(driver)
    try:
        assert bench.manifest().benchmark == "fake_manipulation"
        obs = bench.start_episode(task_id="fake_pick_place", seed=2, episode_id="roundtrip")
        assert obs.episode_id == "roundtrip"
        assert driver.health().connected
        assert bench.query("workspace_bounds")["x"] == [0.1, 0.8]
        assert bench.hold(0.5).sim_time_s == 0.5
        assert bench.observe().metadata["estimated_target_xy"] == [0.4, 0.01]
        blocked = bench.step(
            ActionPayload(action_id="overstep", kind="eef_pose", target_pose=(2, 0, 0))
        )
        assert not blocked.accepted
        assert bench.observe().sim_time_s == 0.5

        driver.estop("联调")
        action = ActionPayload(action_id="move", kind="directional_delta", delta_pose=(0.01, 0, 0))
        assert not bench.step(action).accepted
        assert bench.observe().estop_engaged
        driver.reset_estop("操作者")
        assert bench.step(action).accepted
        assert not bench.evaluate_offline().physical_success
    finally:
        bench.close()
    assert not driver.health().connected


def test_subprocess_observes_without_advancing_time() -> None:
    from bigsmall_harness.drivers.compat import EnvAdapterDriver

    host = SubprocessBenchmarkHost("bigsmall_harness.envs.fake_env:FakeManipulationAdapter")
    driver = EnvAdapterDriver(host)
    try:
        driver.connect()
        initial = driver.read_observation()
        assert driver.read_observation().sim_time_s == initial.sim_time_s == 0
        assert driver.hold(0.1).accepted
        assert driver.read_observation().sim_time_s == 0.1
    finally:
        driver.disconnect()


def test_driver_registry_resolves_builtin_aliases() -> None:
    from bigsmall_harness.drivers.registry import DriverRegistry

    registry = DriverRegistry()
    assert set(registry.names()) >= {
        "fake_arm",
        "libero",
        "bigsmall_franka",
        "ros2_moveit_dry_run",
        "isaac_franka",
    }
    driver = registry.create("fake_manipulation")
    try:
        driver.connect()
        assert driver.capabilities().driver_id == "fake_arm"
    finally:
        driver.disconnect()


def test_registered_driver_can_be_served_as_a_benchmark() -> None:
    from bigsmall_harness.envs.registry import create_adapter

    adapter = create_adapter("fake_arm")
    try:
        initial = adapter.start_episode(task_id="fake_pick_place", seed=0, episode_id="bench")
        assert adapter.hold(0.5).sim_time_s > initial.sim_time_s
        assert adapter.evaluate_offline().failure_reason == "GOAL_NOT_REACHED"
    finally:
        adapter.close()


def test_simulator_dry_run_does_not_dispatch_or_advance() -> None:
    from bigsmall_harness.drivers.compat import EnvAdapterDriver

    driver = EnvAdapterDriver(FakeManipulationAdapter(), stage="dry_run")
    try:
        driver.connect()
        action = ActionPayload(action_id="try", kind="directional_delta", delta_pose=(0.01, 0, 0))
        assert driver.send_command(action).physics_steps == 0
        assert driver.hold(0.5).physics_steps == 0
        assert driver.read_observation().sim_time_s == 0
    finally:
        driver.disconnect()


def test_reverse_bridge_enforces_shadow_and_ends_offline_evaluation() -> None:
    from bigsmall_harness.drivers.compat import DriverBenchmarkAdapter, EnvAdapterDriver

    underlying = FakeManipulationAdapter()

    class PermissivePlugin(EnvAdapterDriver):
        def send_command(self, action: ActionPayload) -> StepFeedback:
            return underlying.step(action)

    driver = PermissivePlugin(underlying, stage="shadow")
    adapter = DriverBenchmarkAdapter(driver)
    try:
        adapter.start_episode(task_id="fake_pick_place", seed=0, episode_id="shadow")
        action = ActionPayload(action_id="try", kind="directional_delta", delta_pose=(0.01, 0, 0))
        assert adapter.step(action).physics_steps == 0
        assert adapter.observe().sim_time_s == 0
        adapter.evaluate_offline()
        with pytest.raises(RuntimeError, match="驱动尚未连接"):
            driver.read_observation()
    finally:
        adapter.close()
