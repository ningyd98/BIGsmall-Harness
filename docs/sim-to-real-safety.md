# Sim-to-Real 五级门禁与安全规范

发布配置默认 `REAL_MOTION_DISPATCH_ENABLED=false`、`HardwareExecutionGate=LOCKED`。四类真机驱动入口只接受 `MONO_REALTIME_V1`，收到 `SIM_TIME_V1` 或 `WALL_TIME_V1` 会硬性失败。

| 阶段 | 执行边界 | 可观察的证据 |
| --- | --- | --- |
| `simulation` | 仅仿真，可注入时延、丢包或任务扰动 | 仿真种子、时钟域、动作反馈与安全事件 |
| `shadow` | 观察现场或运行影子判断，禁止运动下发 | 只读观测、影子状态、硬件锁定 |
| `dry_run` | 使用安全替身或请求 MoveIt 规划 | `sent_to_hardware == false`、`direct_moveit_execute_called == false` |
| `supervised` | 现场门禁通过后执行，每个运动需要人工批准 | 具名审批、独立急停、硬件及应用双层校验 |
| `guarded_auto` | 现场门禁通过后，在有限工作区和速度限制内运行 | 急停看门狗不超过 500 ms，心跳和护栏事件可审计 |

## 时钟、审批与安全护栏

- `SIM_TIME_V1` 由仿真步进推动。故障注入和推理等待可显式调用 `hold()` 推进物理时间。 `MONO_REALTIME_V1` 使用单调时钟计算持续时间，UTC 锚点用于记录。观测、计划和控制比较前必须确认处在同一时钟域。
- 慢环、快环、技能、手动点动和 REST 控制统一经过确定性 `SafetyShield`。护栏校验工作空间、速度、单次位移和急停状态。快环对动作块逐步检查，审批通过的动作也需要重新检查。
- 急停锁定动作入口并结束或中断运行中的任务。恢复前由具名操作者检查现场，再显式复位。硬件看门狗心跳超期时触发设备停止。
- `MoveItDryRunAdapter` 与默认 `ROS2MoveItDriver` 用于规划演练。检查规划反馈中两个硬件下发标记均为 `false`。

## 现场门禁与回归

用锁定替身检查驱动连接、标定、状态机、拒绝路径及停止行为。所有真机接入应由负责设备的团队验证厂商 SDK、独立急停与看门狗，核对设备坐标单位、工具中心点、关节限位和安全工作区。高等级现场流程需要受信任设备后端、标定文件 SHA-256、具名操作者、UTC 确认、环境解锁确认和有效的有限安全边界。默认样板只演示锁定配置。

```bash
./scripts/bigsmall-harness safety status
./scripts/bigsmall-harness safety verify-shield
.venv/bin/python -m pytest -q tests/test_drivers_and_sim2real.py \
  tests/test_hardware_drivers_redteam.py tests/test_ros2_moveit_driver.py
```

`safety verify-shield` 输出策略版本、指纹、默认限制和硬件锁定状态。测试用替身验证拒绝与停止路径。具体设备边界见 [驱动与策略指南](drivers-and-policies.md)，操作事件见 [Web Studio](web-studio.md)。
