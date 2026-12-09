from bigsmall_harness.hardware import HardwareExecutionGate, HardwareSafetyTier, SafetyGateConfig
from bigsmall_harness.hardware.real_bridge import DryRunBridge, RobotCommand
from bigsmall_harness.hardware.realsense import RealSenseRGBDProvider


def test_default_gate_is_locked() -> None:
    gate = HardwareExecutionGate()
    decision = gate.request_dispatch(
        estop_heartbeat=True,
        joint_speed_rad_s=0.05,
        hand_eye_residual_m=0.001,
        operator_token="token",
    )
    assert decision.hardware_execution_gate == "LOCKED"
    assert not decision.allowed


def test_gated_tier_requires_all_interlocks() -> None:
    gate = HardwareExecutionGate(SafetyGateConfig(real_motion_dispatch_enabled=True))
    gate.set_tier(HardwareSafetyTier.REAL_LOW_SPEED_GATED)
    blocked = gate.request_dispatch(
        estop_heartbeat=False,
        joint_speed_rad_s=0.2,
        hand_eye_residual_m=0.01,
        operator_token=None,
    )
    assert not blocked.allowed
    assert set(blocked.reasons) >= {
        "estop_heartbeat_missing",
        "joint_speed_limit",
        "hand_eye_residual",
        "operator_confirmation_missing",
    }


def test_dry_run_never_dispatches_motion() -> None:
    bridge = DryRunBridge()
    assert bridge.connect()
    assert not bridge.dispatch(RobotCommand(("j",), (0.0,), (0.01,)), operator_token="x")


def test_realsense_calibration_residual_gate() -> None:
    provider = RealSenseRGBDProvider()
    good = provider.calibrate([((0.1, 0.2, 0.3), (0.1, 0.2))])
    assert good.valid
    bad = provider.calibrate([((0.1, 0.2, 0.3), (0.2, 0.2))])
    assert not bad.valid
