"""LeRobot SO-100 / SO-101 的 Feetech 串口接入。"""

from bigsmall_harness.drivers.hardware.base_hardware import BaseHardwareDriver


class LeRobotSO100Driver(BaseHardwareDriver):
    driver_id = "lerobot_so100"
    # 五个机械臂关节。夹爪的独立舵机不计入 TCP 定位自由度。
    dof = 5
    models = ("so100", "so101")
    transport = "Serial/Feetech"
    sdk_module = "lerobot.robots.so_follower"
    sdk_install = "pip install 'lerobot[feetech]'"
    has_gripper = True
