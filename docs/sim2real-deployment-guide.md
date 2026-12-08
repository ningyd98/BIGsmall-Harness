# Sim2Real 部署安全指南（v1.4）

## 默认边界

- `REAL_MOTION_DISPATCH_ENABLED=false`
- `HardwareExecutionGate=LOCKED`
- `HARDWARE_SAFETY_TIER=SIM_ONLY`
- 自动化测试、CI、Web Studio 默认只能运行仿真。

## 四级状态机

1. `SIM_ONLY`：仅 MuJoCo / Isaac Sim / LIBERO / ManiSkill 仿真。
2. `MOVEIT_DRY_RUN`：ROS 2 / MoveIt 2 校验轨迹，不向真实控制器发送运动。
3. `REAL_SHADOW_MONITOR`：读取真实相机/编码器，不发送运动。
4. `REAL_LOW_SPEED_GATED`：必须同时满足显式环境变量、硬件急停心跳、关节速度 ≤0.15 rad/s、手眼残差 <3 mm、人工二次确认令牌与电量阈值。

任何一项不满足，`HardwareExecutionGate` 返回 `LOCKED`，`RealRobotBridge.dispatch()` 返回 `False`。

## 真机前检查

- `scripts/netem_wan_profile.sh <iface> <delay_ms> <loss_pct> <duration_s>` 仅用于实验网卡；脚本 `trap` 退出自动删除 netem，防止锁死实验室网络。
- `RealSenseRGBDProvider.calibrate()` 必须返回 `residual_m < 0.003`。
- 使用 MoveIt 2 dry-run 验证后，人工复核急停与工作空间。

## 禁止事项

- 严禁在 CI 中设置 `REAL_MOTION_DISPATCH_ENABLED=true`。
- 严禁在没有物理急停确认时绕过 `HardwareExecutionGate`。
- 严禁把真实相机/编码器数据写入未经脱敏的公开结果。
