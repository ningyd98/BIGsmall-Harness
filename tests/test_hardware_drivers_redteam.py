"""在无机械臂环境验证真机入口及四种安全替身。"""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime

import pytest

from bigsmall_harness.core.safety import HardwareUnlockToken, SafetyLimits
from bigsmall_harness.schemas import ActionPayload


@pytest.fixture(params=["franka_fci", "ur_rtde", "piper_can", "lerobot_so100"])
def driver_factory(request):
    from bigsmall_harness.drivers.hardware import HARDWARE_FACTORIES

    return HARDWARE_FACTORIES[request.param]


@pytest.fixture
def armed(driver_factory, tmp_path, monkeypatch):
    monkeypatch.setenv("BIGSMALL_ALLOW_REAL_HARDWARE", "true")
    calibration = tmp_path / "calibration.json"
    calibration.write_bytes(b'{"site": "dry-run-redteam"}')
    token = HardwareUnlockToken(
        calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
        estop_watchdog_ms=500,
        operator_id="operator",
        confirmed_at_utc=datetime.now(UTC),
        env_unlock_ack=True,
    )
    drivers = []

    def make(**kwargs):
        options = {
            "stage": "guarded_auto",
            "safety_limits": SafetyLimits(
                hardware_execution_gate="UNLOCKED", real_motion_dispatch_enabled=True
            ),
            "calibration_path": calibration,
            "unlock_token": token,
        }
        driver = driver_factory(**(options | kwargs))
        driver.connect()
        drivers.append(driver)
        return driver

    yield make

    for driver in drivers:
        driver.disconnect()


def move(delta=(0.01, 0.0, 0.0), **kwargs):
    return ActionPayload(action_id="jog", kind="directional_delta", delta_pose=delta, **kwargs)


@pytest.mark.parametrize("domain", ["SIM_TIME_V1", "WALL_TIME_V1"])
def test_foreign_clock_rejected_at_constructor_and_motion(driver_factory, armed, domain):
    with pytest.raises(ValueError, match="MONO_REALTIME_V1"):
        driver_factory(clock_domain=domain)
    driver = armed()
    with pytest.raises(ValueError, match="MONO_REALTIME_V1"):
        driver.send_command(move(params={"clock_domain": domain}))
    assert driver.health().estop_active


@pytest.mark.parametrize("stage", [None, "shadow"])
def test_locked_entry_rejects_movement(driver_factory, stage):
    driver = driver_factory(stage=stage)
    driver.connect()
    try:
        assert driver.health().details["hardware_execution_gate"] == "LOCKED"
        assert driver.read_observation().clock_domain == "MONO_REALTIME_V1"
        assert driver.send_command(move()).error_code == "HARDWARE_LOCKED"
        assert driver.hold(0.1).error_code == "HARDWARE_LOCKED"
        assert not driver.health().details["sent_to_hardware"]
    finally:
        driver.disconnect()


def test_registry_supplies_each_stand_in(driver_factory):
    from bigsmall_harness.drivers import DriverRegistry

    driver = DriverRegistry(discover=False).create(
        driver_factory.driver_id, stage="dry_run", adapter_kwargs={"dry_run_simulator": True}
    )
    assert isinstance(driver, driver_factory)
    assert driver.capabilities().is_simulated


@pytest.mark.parametrize("calibration_path", [None, "missing.json"])
def test_unverified_calibration_latches_estop(armed, calibration_path):
    driver = armed(calibration_path=calibration_path)
    feedback = driver.send_command(move())
    assert not feedback.accepted
    assert feedback.error_code == "CALIBRATION_INVALID"
    assert driver.health().estop_active


def test_calibration_edit_cannot_reuse_existing_unlock(armed, tmp_path):
    driver = armed()
    (tmp_path / "calibration.json").write_text("changed", encoding="utf-8")
    assert driver.send_command(move()).error_code == "CALIBRATION_INVALID"
    assert driver.health().estop_active


def test_environment_unlock_is_rechecked_on_every_move(armed, monkeypatch):
    driver = armed()
    assert driver.send_command(move()).accepted
    monkeypatch.delenv("BIGSMALL_ALLOW_REAL_HARDWARE")
    assert driver.send_command(move()).error_code == "HARDWARE_LOCKED"
    assert driver.health().estop_active


def test_watchdog_expires_without_a_motion_call(armed):
    driver = armed(watchdog_ms=25)
    # Avoid timing the scheduler. The latch must already be present when observed,
    # and observation traffic cannot revive the expired authorization.
    time.sleep(0.06)
    assert driver.read_observation().estop_engaged
    assert driver.health().details["estop_reason"] == "WATCHDOG_TIMEOUT"
    assert not driver.health().watchdog_ok
    assert not driver.send_command(move()).accepted


@pytest.mark.parametrize(
    ("action", "code"),
    [
        (
            ActionPayload(action_id="absolute", kind="eef_pose", target_pose=(2.0, 0.0, 0.25)),
            "WORKSPACE_BOUND_EXCEEDED",
        ),
        (
            ActionPayload(action_id="absolute", kind="eef_pose", target_pose=(0.4, 0.0, 0.25)),
            "DELTA_STEP_EXCEEDS_LIMIT",
        ),
        (move((0.3, 0.0, 0.0)), "DELTA_STEP_EXCEEDS_LIMIT"),
        (
            ActionPayload(
                action_id="absolute", kind="eef_pose", target_pose=(float("nan"), 0.0, 0.25)
            ),
            "NON_FINITE_POSE",
        ),
        (move((float("nan"), 0.0, 0.0)), "DELTA_STEP_EXCEEDS_LIMIT"),
        (move(expected_duration_s=0.001), "TCP_VELOCITY_LIMIT_EXCEEDED"),
        (move(params={"tcp_velocity": 500}), "TCP_VELOCITY_LIMIT_EXCEEDED"),
        (move(params={"force_execute": True}), "SAFETY_BYPASS_REJECTED:force_execute"),
        (move(chunk=({"delta_pose": (1, 0, 0)},)), "DELTA_STEP_EXCEEDS_LIMIT"),
        (move(chunk=({"delta_pose": (0.01, 0, 0)},)), "INVALID_MOTION_PAYLOAD"),
    ],
)
def test_unsafe_command_latches_stop_without_moving(armed, action, code):
    driver = armed()
    before = driver.read_observation()
    feedback = driver.send_command(action)
    assert not feedback.accepted
    assert feedback.error_code == code
    assert driver.health().estop_active
    assert driver.read_observation().tcp_pose == before.tcp_pose


def test_estop_requires_named_token_operator_and_stays_latched(armed):
    driver = armed()
    driver.estop("operator request")
    assert driver.send_command(move()).error_code == "EMERGENCY_STOP_ENGAGED"
    for operator in ("", "somebody else"):
        with pytest.raises(ValueError, match="操作者"):
            driver.reset_estop(operator)
        assert driver.health().estop_active

    driver.disconnect()
    driver.connect()
    assert driver.health().estop_active
    driver.reset_estop("operator")
    assert not driver.health().estop_active
    assert driver.send_command(move()).accepted


def test_calibrated_standin_processes_absolute_and_relative_motion(armed):
    driver = armed()
    initial = driver.read_observation()
    assert driver.send_command(move()).accepted
    absolute = tuple(x + dx for x, dx in zip(initial.tcp_pose[:3], (0.02, 0.02, 0), strict=True))
    result = driver.send_command(
        ActionPayload(action_id="position", kind="eef_pose", target_pose=absolute)
    )
    assert result.accepted
    assert result.observation.tcp_pose[:3] == pytest.approx(absolute)
    assert result.observation.clock_domain == "MONO_REALTIME_V1"
    assert result.details["sent_to_hardware"] is False
    assert driver.health().details["real_motion_dispatch_enabled"] is False
    assert driver.hold(0.01).accepted


def test_supervised_has_no_implicit_per_command_approval(armed):
    driver = armed(stage="supervised")
    assert driver.send_command(move()).error_code == "HITL_REQUIRED"


@pytest.mark.parametrize("driver_factory", ["franka_fci"], indirect=True)
def test_franka_gripper_uses_the_same_motion_gate(armed):
    driver = armed()
    previous = driver.read_observation()
    close = driver.set_gripper(False)
    assert close.accepted and not close.observation.gripper_open
    assert close.observation.tcp_pose == previous.tcp_pose
    driver.estop("operator request")
    assert not driver.set_gripper(True).accepted


class _RecordingBackend:
    """纯内存设备边界，记录门禁是否真正放行和急停是否送达。"""

    def __init__(self, dof):
        from threading import Event

        from bigsmall_harness.drivers.hardware import HardwareState

        joints = (0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0) if dof == 7 else (0.0,) * dof
        self.state = HardwareState((0.0, 0.0, 0.25, 0.0, 0.0, 0.0), joints)
        self.stopped = Event()
        self.commands = []
        self.connect_options = None
        self.releases = []

    def connect(self, **options):
        self.connect_options = options

    def disconnect(self):
        pass

    def read_state(self):
        return self.state

    def kick_watchdog(self):
        pass

    def dispatch(self, setpoint):
        if self.stopped.is_set():
            raise RuntimeError("device refused setpoint while stopped")
        self.commands.append(setpoint)

    def estop(self):
        self.stopped.set()

    def reset_estop(self, operator_id):
        self.releases.append(operator_id)
        self.stopped.clear()


@pytest.fixture
def recorded_backend(driver_factory, monkeypatch):
    from types import ModuleType

    from bigsmall_harness.drivers.hardware import base_hardware

    backend = _RecordingBackend(driver_factory.dof)
    imports = []

    def load_sdk(name):
        imports.append(name)
        return ModuleType(name)

    monkeypatch.setattr(base_hardware, "import_module", load_sdk)
    return backend, imports


def test_device_watchdog_latches_independently_of_public_calls(armed, recorded_backend):
    backend, imports = recorded_backend
    driver = armed(
        dry_run_simulator=False,
        backend_factory=lambda sdk: backend,
        watchdog_ms=25,
    )
    assert len(imports) == 1
    assert backend.connect_options["watchdog_ms"] == 25
    assert backend.stopped.wait(1)
    assert driver.health().details["estop_reason"] == "WATCHDOG_TIMEOUT"
    assert not driver.send_command(move()).accepted
    assert backend.commands == []


def test_device_receives_only_the_normalized_setpoint(armed, recorded_backend):
    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    result = driver.send_command(move(params={"tcp_velocity": 0.021, "joint_velocity": 0.2}))
    assert result.accepted
    assert result.details["sent_to_hardware"]
    assert len(backend.commands) == 1
    assert backend.commands[0].tcp_pose == (0.01, 0, 0.25, 0, 0, 0)
    assert backend.commands[0].tcp_velocity == 0.021
    assert backend.commands[0].joint_velocity_limit == 0.2
    assert driver.send_command(move(params={"raw_sdk_order": "servo"})).safety_violation
    assert backend.stopped.is_set()
    assert len(backend.commands) == 1


def test_sdk_is_loaded_only_on_real_connection(driver_factory, monkeypatch):
    from bigsmall_harness.drivers.hardware import base_hardware

    imports = []

    def missing(name):
        imports.append(name)
        raise ImportError(name)

    monkeypatch.setattr(base_hardware, "import_module", missing)
    stand_in = driver_factory()
    stand_in.connect()
    try:
        driver = driver_factory(dry_run_simulator=False)
        assert imports == []
        with pytest.raises(RuntimeError, match="请在当前 Python 环境运行 pip install"):
            driver.connect()
        assert imports == [driver_factory.sdk_module]
        assert not driver.health().connected
    finally:
        stand_in.disconnect()


def test_locked_device_does_not_arm_its_watchdog_or_release_estop(armed, recorded_backend):
    backend, _ = recorded_backend
    driver = armed(stage="shadow", dry_run_simulator=False, backend_factory=lambda sdk: backend)
    assert backend.connect_options == {"calibration": None, "watchdog_ms": None}
    assert not driver.send_command(move()).accepted
    assert backend.commands == []
    driver.estop("operator request")
    with pytest.raises(ValueError, match="LOCKED"):
        driver.reset_estop("operator")
    assert backend.releases == []


def test_real_motion_stage_never_opens_a_locked_backend(driver_factory, recorded_backend):
    backend, imports = recorded_backend
    driver = driver_factory(
        stage="guarded_auto", dry_run_simulator=False, backend_factory=lambda sdk: backend
    )
    with pytest.raises(ValueError, match="LOCKED"):
        driver.connect()
    assert imports == []
    assert backend.connect_options is None
    assert driver.health().estop_active


def test_real_read_traffic_cannot_renew_watchdog_after_calibration_changes(
    armed, recorded_backend, tmp_path
):
    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    (tmp_path / "calibration.json").write_text("revoked", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        driver.read_observation()
    assert backend.stopped.is_set()
    assert driver.health().details["estop_reason"] == "CALIBRATION_INVALID"


def test_supervised_approval_runs_outside_watchdog_lock(armed, recorded_backend):
    backend, _ = recorded_backend

    # A delayed operator must not stall delivery of the independent watchdog.
    def approve(action):
        return backend.stopped.wait(0.5)

    driver = armed(
        stage="supervised",
        dry_run_simulator=False,
        backend_factory=lambda sdk: backend,
        supervised_approval=approve,
        watchdog_ms=80,
    )
    assert driver.send_command(move()).error_code == "EMERGENCY_STOP_ENGAGED"
    assert backend.stopped.is_set()
    assert backend.commands == []


def test_supervised_approval_cannot_change_the_validated_action(armed):
    def approve(action):
        action.params["force_execute"] = True
        return True

    driver = armed(stage="supervised", supervised_approval=approve)
    assert driver.send_command(move()).accepted


def test_approval_from_before_an_estop_and_reset_is_discarded(armed):
    def approve(action):
        driver.estop("operator request")
        driver.reset_estop("operator")
        return True

    driver = armed(stage="supervised", supervised_approval=approve)
    initial = driver.read_observation()
    assert driver.send_command(move()).error_code == "EMERGENCY_STOP_ENGAGED"
    assert driver.read_observation().tcp_pose == initial.tcp_pose


@pytest.mark.parametrize("driver_factory", ["franka_fci"], indirect=True)
def test_franka_reports_out_of_range_live_joints(armed, recorded_backend):
    from dataclasses import replace

    backend, _ = recorded_backend
    driver = armed(robot_model="fr3", dry_run_simulator=False, backend_factory=lambda sdk: backend)
    backend.state = replace(backend.state, joint_positions=(0.0,) * 7)
    assert driver.send_command(move()).error_code == "JOINT_LIMIT_EXCEEDED"
    assert backend.stopped.is_set()
    assert backend.commands == []


def test_stop_reaches_device_while_pre_dispatch_read_is_blocked(
    armed, recorded_backend, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    reading = Event()
    release = Event()
    original_read = backend.read_state

    def stalled_read():
        stale = original_read()
        reading.set()
        assert release.wait(2)
        return stale

    monkeypatch.setattr(backend, "read_state", stalled_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        command = pool.submit(driver.send_command, move())
        try:
            assert reading.wait(1)
            stopped = pool.submit(driver.estop, "operator request")
            assert backend.stopped.wait(0.2)
            stopped.result(timeout=0.2)
            assert driver.health().estop_active
            assert driver.send_command(move()).error_code == "EMERGENCY_STOP_ENGAGED"
        finally:
            release.set()

    assert command.result().error_code == "EMERGENCY_STOP_ENGAGED"
    assert backend.commands == []


def test_watchdog_can_stop_device_while_telemetry_is_blocked(armed, recorded_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend, watchdog_ms=90)
    reading = Event()
    release = Event()

    def stalled_read():
        reading.set()
        assert release.wait(2)
        return backend.state

    monkeypatch.setattr(backend, "read_state", stalled_read)
    with ThreadPoolExecutor() as pool:
        observation = pool.submit(driver.read_observation)
        try:
            assert reading.wait(1)
            assert backend.stopped.wait(0.4)
            assert driver.health().details["estop_reason"] == "WATCHDOG_TIMEOUT"
        finally:
            release.set()

    try:
        result = observation.result()
    except ValueError as exc:
        assert "看门狗时限" in str(exc)
    else:
        assert result.estop_engaged


def test_approval_is_discarded_after_reconnect_with_same_sdk_object(armed, recorded_backend):
    backend, _ = recorded_backend

    def approve(action):
        driver.disconnect()
        driver.connect()
        return True

    driver = armed(
        stage="supervised",
        dry_run_simulator=False,
        backend_factory=lambda sdk: backend,
        supervised_approval=approve,
    )
    assert not driver.send_command(move()).accepted
    assert backend.commands == []


def test_estop_during_reset_telemetry_invalidates_release(armed, recorded_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    driver.estop("initial stop")
    reading = Event()
    release = Event()

    def stalled_read():
        reading.set()
        assert release.wait(2)
        return backend.state

    monkeypatch.setattr(backend, "read_state", stalled_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reset = pool.submit(driver.reset_estop, "operator")
        try:
            assert reading.wait(1)
            stop = pool.submit(driver.estop, "renewed stop")
            stop.result(timeout=0.2)
        finally:
            release.set()

    with pytest.raises(RuntimeError, match="解除急停"):
        reset.result()
    assert driver.health().estop_active
    assert backend.releases == []


def test_estop_reaches_device_while_dispatch_is_waiting(armed, recorded_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    submitting = Event()
    release = Event()
    original_dispatch = backend.dispatch

    def delayed_dispatch(setpoint):
        submitting.set()
        assert release.wait(2)
        original_dispatch(setpoint)

    monkeypatch.setattr(backend, "dispatch", delayed_dispatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        command = pool.submit(driver.send_command, move())
        try:
            assert submitting.wait(1)
            stopped = pool.submit(driver.estop, "operator request")
            assert backend.stopped.wait(0.2)
            stopped.result(timeout=0.2)
        finally:
            release.set()

    assert command.result().error_code == "EMERGENCY_STOP_ENGAGED"
    assert backend.commands == []


def test_reasserted_estop_wins_over_in_progress_device_reset(armed, recorded_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    backend, _ = recorded_backend
    driver = armed(dry_run_simulator=False, backend_factory=lambda sdk: backend)
    driver.estop("initial stop")
    resetting = Event()
    release = Event()
    original_reset = backend.reset_estop

    def delayed_reset(operator_id):
        resetting.set()
        assert release.wait(2)
        original_reset(operator_id)

    monkeypatch.setattr(backend, "reset_estop", delayed_reset)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reset = pool.submit(driver.reset_estop, "operator")
        try:
            assert resetting.wait(1)
            stop = pool.submit(driver.estop, "renewed stop")
            stop.result(timeout=0.2)
        finally:
            release.set()

    with pytest.raises(RuntimeError, match="解除急停"):
        reset.result()
    assert backend.stopped.is_set()
    assert driver.health().estop_active
    assert driver.send_command(move()).error_code == "EMERGENCY_STOP_ENGAGED"
