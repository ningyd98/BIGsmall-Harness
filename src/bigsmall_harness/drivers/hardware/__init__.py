"""可注册的安全锁定真机驱动。"""

from bigsmall_harness.drivers.hardware.base_hardware import (
    BaseHardwareDriver,
    HardwareBackend,
    HardwareSetpoint,
    HardwareState,
)
from bigsmall_harness.drivers.hardware.franka_fci import FrankaFCIDriver
from bigsmall_harness.drivers.hardware.lerobot_so100 import LeRobotSO100Driver
from bigsmall_harness.drivers.hardware.piper_can import PiperCANDriver
from bigsmall_harness.drivers.hardware.ur_rtde import URRTDEDriver

HARDWARE_FACTORIES = {
    driver.driver_id: driver
    for driver in (FrankaFCIDriver, URRTDEDriver, PiperCANDriver, LeRobotSO100Driver)
}

__all__ = [
    "HARDWARE_FACTORIES",
    "BaseHardwareDriver",
    "FrankaFCIDriver",
    "HardwareBackend",
    "HardwareSetpoint",
    "HardwareState",
    "LeRobotSO100Driver",
    "PiperCANDriver",
    "URRTDEDriver",
]
