"""AgileX Piper 的 CAN 接入。"""

from bigsmall_harness.drivers.hardware.base_hardware import BaseHardwareDriver


class PiperCANDriver(BaseHardwareDriver):
    driver_id = "piper_can"
    dof = 6
    models = ("piper",)
    transport = "CAN"
    sdk_module = "piper_sdk"
    sdk_install = "pip install piper_sdk"
