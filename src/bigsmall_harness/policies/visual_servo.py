"""10–20 Hz 动态视觉伺服：移动目标截取与速度前馈。"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ServoCommand:
    delta_xyz: tuple[float, float, float]
    target_error_m: float
    converged: bool


class DynamicVisualServo:
    """确定性比例伺服；每一帧重新读取在线估计，不使用物体真值轨迹。"""

    def __init__(
        self,
        *,
        frequency_hz: float = 20.0,
        gain: float = 0.7,
        max_step_m: float = 0.035,
        tolerance_m: float = 0.004,
    ) -> None:
        if not 10.0 <= frequency_hz <= 20.0:
            raise ValueError("动态视觉伺服频率必须在 10–20 Hz")
        if not 0.0 < gain <= 1.0:
            raise ValueError("伺服增益必须在 (0, 1]")
        if not math.isfinite(max_step_m) or max_step_m <= 0:
            raise ValueError("最大步长必须为有限正数")
        self.frequency_hz = frequency_hz
        self.period_s = 1.0 / frequency_hz
        self.gain = gain
        self.max_step_m = max_step_m
        self.tolerance_m = tolerance_m

    def command(
        self,
        tcp_xyz: tuple[float, float, float],
        target_xyz: tuple[float, float, float],
        *,
        velocity_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> ServoCommand:
        dx = target_xyz[0] - tcp_xyz[0]
        dy = target_xyz[1] - tcp_xyz[1]
        dz = target_xyz[2] - tcp_xyz[2]
        error = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not math.isfinite(error):
            raise ValueError("伺服目标包含非有限值")
        if error <= self.tolerance_m:
            return ServoCommand((0.0, 0.0, 0.0), error, True)
        # 速度前馈：按一个控制周期补偿目标运动，抑制跟踪滞后。
        fx = dx * self.gain + velocity_xyz[0] * self.period_s
        fy = dy * self.gain + velocity_xyz[1] * self.period_s
        fz = dz * self.gain + velocity_xyz[2] * self.period_s
        norm = math.sqrt(fx * fx + fy * fy + fz * fz)
        if norm > self.max_step_m:
            scale = self.max_step_m / norm
            fx, fy, fz = fx * scale, fy * scale, fz * scale
        return ServoCommand((fx, fy, fz), error, False)
