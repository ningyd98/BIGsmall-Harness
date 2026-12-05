"""Universal Robots UR5e / UR10e 的 RTDE 接入。"""

from bigsmall_harness.drivers.hardware.base_hardware import BaseHardwareDriver


class URRTDEDriver(BaseHardwareDriver):
    driver_id = "ur_rtde"
    dof = 6
    models = ("ur5e", "ur10e")
    transport = "RTDE"
    sdk_module = "rtde_receive"
    sdk_install = "pip install ur_rtde"
