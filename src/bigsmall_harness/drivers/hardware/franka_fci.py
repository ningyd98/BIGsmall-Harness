"""Franka Panda / FR3 的 FCI 接入。"""

from uuid import uuid4

from bigsmall_harness.drivers.hardware.base_hardware import BaseHardwareDriver
from bigsmall_harness.schemas.models import ActionPayload, StepFeedback


class FrankaFCIDriver(BaseHardwareDriver):
    driver_id = "franka_fci"
    dof = 7
    models = ("panda", "fr3")
    transport = "FCI"
    sdk_module = "pylibfranka"
    sdk_install = "pip install pylibfranka"
    has_gripper = True
    # 厂商机型文件 https://github.com/frankarobotics/franka_ros/tree/develop/franka_description/robots
    joint_limits_by_model = {
        "panda": (
            (-2.8973, 2.8973),
            (-1.7628, 1.7628),
            (-2.8973, 2.8973),
            (-3.0718, -0.0698),
            (-2.8973, 2.8973),
            (-0.0175, 3.7525),
            (-2.8973, 2.8973),
        ),
        "fr3": (
            (-2.3093, 2.3093),
            (-1.5133, 1.5133),
            (-2.4937, 2.4937),
            (-2.7478, -0.4461),
            (-2.4800, 2.4800),
            (0.8521, 4.2094),
            (-2.6895, 2.6895),
        ),
    }

    def set_gripper(self, opened: bool) -> StepFeedback:
        if type(opened) is not bool:
            raise ValueError("夹爪打开状态必须是布尔值")
        return self.send_command(
            ActionPayload(
                action_id=uuid4().hex,
                kind="skill",
                skill_name="RELEASE" if opened else "GRASP",
                params={"gripper": -1 if opened else 1},
            )
        )
