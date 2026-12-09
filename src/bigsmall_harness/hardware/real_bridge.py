"""Real robot bridge abstraction; dispatch is gated and default-disabled."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from bigsmall_harness.hardware.safety_tier import HardwareExecutionGate, HardwareSafetyTier


@dataclass(frozen=True)
class RobotCommand:
    joint_names: tuple[str, ...]
    positions_rad: tuple[float, ...]
    velocities_rad_s: tuple[float, ...]
    source: str = "sim"


class RealRobotBridge(ABC):
    def __init__(self, *, gate: HardwareExecutionGate | None = None) -> None:
        self.gate = gate or HardwareExecutionGate()
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    @abstractmethod
    def connect(self) -> bool: ...

    @abstractmethod
    def read_encoders(self) -> dict[str, float]: ...

    @abstractmethod
    def read_cameras(self) -> dict[str, Any]: ...

    def dispatch(self, command: RobotCommand, *, operator_token: str | None = None) -> bool:
        decision = self.gate.request_dispatch(
            estop_heartbeat=True,
            joint_speed_rad_s=max(command.velocities_rad_s, default=0.0),
            hand_eye_residual_m=0.002,
            operator_token=operator_token,
        )
        if not decision.allowed:
            return False
        return self._raw_dispatch(command)

    def _raw_dispatch(self, command: RobotCommand) -> bool:
        del command
        return False


class DryRunBridge(RealRobotBridge):
    """MoveIt2 dry-run bridge: validates commands without motion dispatch."""

    def connect(self) -> bool:
        self._connected = True
        self.gate.set_tier(HardwareSafetyTier.MOVEIT_DRY_RUN)
        return True

    def read_encoders(self) -> dict[str, float]:
        return {}

    def read_cameras(self) -> dict[str, Any]:
        return {}

    def _raw_dispatch(self, command: RobotCommand) -> bool:
        del command
        return False


class MoveIt2Bridge(DryRunBridge):
    """Skeleton for ROS 2 FollowJointTrajectory; intentionally no motion."""

    def __init__(
        self, *, action_name: str = "/joint_trajectory_controller/follow_joint_trajectory"
    ) -> None:
        super().__init__()
        self.action_name = action_name
