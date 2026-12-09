"""Gated Sim2Real hardware boundary. Defaults are always LOCKED."""

from bigsmall_harness.hardware.real_bridge import RealRobotBridge
from bigsmall_harness.hardware.safety_tier import (
    HardwareExecutionGate,
    HardwareSafetyTier,
    SafetyGateConfig,
    SafetyGateDecision,
)

__all__ = [
    "HardwareExecutionGate",
    "HardwareSafetyTier",
    "RealRobotBridge",
    "SafetyGateConfig",
    "SafetyGateDecision",
]
