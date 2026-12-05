# 本体驱动、ROS 2 与快慢双系统

`EmbodimentDriver` 是应用运行时的硬件抽象。驱动负责能力声明、连接、在线观测、受约束的动作、保持、急停和只读查询。应用可通过 `AppSpec.driver` 和 YAML profile 选择驱动。

```bash
./scripts/bigsmall-harness driver list
./scripts/bigsmall-harness driver inspect fake_arm
./scripts/bigsmall-harness driver test fake_arm
```

## 仿真与规划后端

| 应用驱动 | 基准标识 / Profile | 运行时与验证方式 |
| --- | --- | --- |
| `fake_arm` | `fake_manipulation` | CPU 同进程，运行完整五步技能和扰动恢复 |
| `bigsmall_franka`（也可用 `mujoco_franka`） | `bigsmall_franka` / `bigsmall_mujoco` | 同级 BIGsmall 的 MuJoCo EGL，验证扫描与 320×240 相机帧 |
| `libero` | `libero` | 隔离 Python 3.11 环境，样板验证两路 256×256 相机 |
| `ros2_moveit` | `ros2_moveit_dry_run` / `ros2_moveit` | ROS 2 Jazzy 与 MoveIt 2，验证 Panda 规划结果 |
| `isaac_franka` | `isaac_franka` / `isaac_sim` | Isaac Sim 6.0，物理仿真启用显存守卫 |

`ros2_moveit` 默认处于 `dry_run`，接受规划请求，返回轨迹点数与碰撞校验信息。 `shadow` 阶段提供只读观测。规划演练应记录 `sent_to_hardware == false` 和 `direct_moveit_execute_called == false`。可选运行时配置和切换方式见 [工作站换底座示例](../apps/tabletop_arm_workstation/README.md) 和 [MoveIt 2 官方文档](https://moveit.picknik.ai/main/index.html)。

## 真机插件与厂商后端

| 插件标识 | 设备与接入契约 |
| --- | --- |
| `franka_fci` | Panda / FR3，Franka Control Interface，七轴关节限位、TCP 限速和夹爪 |
| `ur_rtde` | UR5e / UR10e，Universal Robots RTDE，六轴状态和动作约束 |
| `piper_can` | AgileX Piper，六轴 CAN 接口，需校验驱动通信和夹爪映射 |
| `lerobot_so100` | SO-100 / SO-101，Feetech 串口，需校验舵机映射和关节标定 |

默认使用锁定替身。接入现场设备时，由设备负责人安装适用厂商 SDK 并注入受信任的设备后端，按 [Sim-to-Real 安全规范](sim-to-real-safety.md) 验证标定、看门狗与急停。四类插件统一校验 `MONO_REALTIME_V1`。本版验收覆盖硬件替身和 MoveIt 规划演练。

## System 2 慢环与 System 1 快环

慢环以配置的 0.2–2 Hz 组织子目标、技能和重规划。快环以配置的 10–50 Hz 读取在线图像与本体状态、生成基础动作，每一步都检查抢占、急停、观测一致性与安全约束。策略超时、失去连通或输出无效时，控制器可安全保持并请求重规划。配置频率是目标调度频率，实测值可在 Studio「技能与策略」查看。

`visual_servo` 用在线目标位姿估计做闭环增量伺服。 `moveit_motion` 生成规划目标。 `vla_http` 将独立推理服务适配为策略，支持单步和动作块。应用可用以下配置创建 20 Hz 快环实例。

```yaml
policies:
  - name: vla_http
    policy_id: tabletop_policy
    fast_hz: 20
    slow_hz: 1
    max_steps: 100
    options:
      url: http://127.0.0.1:8766
      protocol_adapter: bigsmall_v1
      timeout_s: 0.05
```

技能可通过 `ActionPayload(kind="skill", params={"fast_policy": "tabletop_policy"}, ...)` 引用策略，并按任务传入目标。

## 接入 LeRobot、OpenVLA 与本地模拟服务

Harness HTTP 客户端调用 `GET /health` 和 `POST /predict`。在原生推理服务旁提供适配层，负责图像解码、模型预处理、动作反归一化、坐标系和单位转换。配置中的 URL 指向该适配层。

| `protocol_adapter` | 请求格式与应用 |
| --- | --- |
| `bigsmall_v1` | Harness 结构化观测、世界状态和子目标 |
| `lerobot_http` | `task` 与 `observation`，包含本体向量和按相机命名的 PNG Base64，用于接入 LeRobot 的 ACT、Diffusion Policy、π₀ 或 SmolVLA 等策略 |
| `openvla_http` | `instruction`、首路 PNG Base64 图像和本体向量，用于接入 OpenVLA |

健康响应可返回 `{"status":"ok"}`。预测响应使用 `action`、`actions` 或 `action_chunk`，动作可为 Harness 基础动作对象。默认向量解码器只接受米制 XYZ 增量。其他动作布局应在适配层转换，或在 Python 工厂显式注入 `action_decoder`，并用仿真验证方向、尺度、动作块边界和超时行为。[LeRobot 官方异步推理指南](https://huggingface.co/docs/lerobot/main/async) · [OpenVLA 官方部署说明](https://github.com/openvla/openvla)

用两个终端检查本机协议。先启动模拟服务，再运行列表与连通检查。

```bash
./scripts/bigsmall-harness policy serve-mock --protocol-adapter bigsmall_v1 --chunk-size 4
```

```bash
./scripts/bigsmall-harness policy list
./scripts/bigsmall-harness policy ping http://127.0.0.1:8766
```

回环服务也可切换到另外两种协议。联调位置、时序和急停测试见 [双频与 VLA 单测](../tests/test_dual_rate_and_vla.py) 和 [应用策略单测](../tests/test_policy_application.py)。
