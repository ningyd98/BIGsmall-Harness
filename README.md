# BIGsmall-Harness：开源通用具身智能应用框架

**v1.0.0-alpha.1** · Python 3.12 · Apache-2.0

BIGsmall-Harness 把本体驱动、在线感知、技能编排和快环策略组合成可常驻运行的具身应用。通过中文 Web Studio 下发任务、审批动作、观察多视角画面和回放会话。首个官方样板是桌面机械臂智能工作站，用 CPU 即可完整演示扫描、定位、接近、抓取和搬运放置。

## 与现有生态的关系

| 生态 | 主要能力 | BIGsmall-Harness 如何接入 |
| --- | --- | --- |
| [ROS 2 / MoveIt 2](https://moveit.picknik.ai/main/index.html) | 机器人通信与运动规划 | 复用 ROS 2 Jazzy 的规划链路，在应用层增加模型编排、快慢环、G3/G4 与上线门禁 |
| [LeRobot](https://github.com/huggingface/lerobot) / [OpenVLA](https://github.com/openvla/openvla) | 策略训练、部署与推理 | 将推理服务通过 HTTP 适配为 `FastPolicy`，纳入长流程技能编排、安全约束和回放 |
| [SenseNova-RoboRSI](https://github.com/OpenSenseNova/SenseNova-RoboRSI) | 具身智能体构建、评测与迭代 | 借鉴冻结 ICL、只读工具与隔离协议，并将这些机制接入常驻应用与 Sim-to-Real 分级验证 |

## 三分钟启动桌面机械臂工作站

在仓库根目录执行。已有开发环境时可跳过依赖安装。默认使用 `fake_arm` 和内置中文任务路由，无需 GPU、模型服务或 API 密钥。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -e '.[dev,studio,observability]'
app_dir=apps/tabletop_arm_workstation
./scripts/bigsmall-harness app run --app "$app_dir/app.yaml" '扫描工作台'
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml"
```

扫描任务应返回 `SUCCEEDED`。保持 Studio 运行，打开 [本机工作站](http://127.0.0.1:7860)。

1. 在「任务控制台」查看实时相机，提交「把目标物体搬到目标区」。
2. 抓取进入等待审批时，在「人工介入与安全」核对动作并批准。
3. 回到「任务控制台」查看放置结果，在「会话与回放」查看事件时间线。

可用同一应用切换 MuJoCo Franka、LIBERO、Isaac Sim、MoveIt 规划演练或锁定硬件替身。具体任务、运行时和扰动演练见 [样板应用教程](apps/tabletop_arm_workstation/README.md)。

## 十层架构

```mermaid
flowchart TB
    UI["1 · 控制面 · Web Studio / CLI"]
    APP["2 · 应用运行时 · EmbodiedApp / 任务队列 / HITL"]
    AGENT["3 · 慢环规划 · EmbodiedAgent / ModelGateway"]
    SKILL["4 · 技能与工具 · Skill DAG / 冻结 ICL / MCP"]
    POLICY["5 · 快环策略 · FastPolicy / VLA / 视觉伺服"]
    PERCEPTION["6 · 在线感知 · SensorBus / WorldState"]
    MW["7 · 实时中间件 · 世界时钟 / G3 / G4 / SafetyShield / 云边调度"]
    SCHEMA["8 · 核心与协议 · 双时钟域 / Schema / 隔离传输"]
    DRIVER["9 · 本体驱动 · HAL / 仿真 / ROS 2 / 硬件插件"]
    REPLAY["10 · 验证和回放 · Benchmark / Replay / 数据集导出"]
    UI --> APP
    APP --> AGENT --> SKILL --> MW
    AGENT --> POLICY --> MW
    DRIVER --> PERCEPTION
    PERCEPTION --> AGENT
    PERCEPTION --> POLICY
    MW --> SCHEMA --> DRIVER
    APP --> REPLAY
    DRIVER --> REPLAY
    REPLAY --> UI
```

System 2 慢环（0.2–2 Hz）分解任务、组织技能与重规划。System 1 快环（10–50 Hz）消费在线观测和当前子目标，输出逐步校验的控制动作。G3 根据观测陈旧度、执行时长和几何误差拦截过期规划。G4 根据已提交的物理效果恢复受影响的技能子图，并跟踪 `completed_resubmissions`。仿真可用 `SIM_TIME_V1` 和显式 `hold()` 在模型延迟期间推进世界。

[驱动与策略指南](docs/drivers-and-policies.md)覆盖四类硬件插件、ROS 2 规划桥、LeRobot/OpenVLA 适配协议及离线策略模拟器。第三方 Driver、Skill、Policy 可通过 Python entry point 注册。

## Sim-to-Real 与离线回归

| 阶段 | 用途 |
| --- | --- |
| `simulation` | 仿真运行，默认真机锁定 |
| `shadow` | 真实观测影子模式，只读验证 |
| `dry_run` | 规划预演或硬件替身，保持真机锁定 |
| `supervised` | 在现场门禁满足后逐项人工监督 |
| `guarded_auto` | 在现场门禁满足后有限自动运行，并校验不超过 500 ms 的急停看门狗 |

发布版默认 `REAL_MOTION_DISPATCH_ENABLED=false`、`HardwareExecutionGate=LOCKED`。真机入口仅接受 `MONO_REALTIME_V1`。慢环、快环、技能、Studio 点动与 REST 控制均经过确定性 `SafetyShield`。[Sim-to-Real 安全规范](docs/sim-to-real-safety.md)

既有 `bench` 和 Exp 6 矩阵继续用于 Sim-in-the-Loop 故障注入、同条件对比、发布回归和轨迹审查。应用会话可用 `replay inspect` 检查，使用 `replay sim-repro` 在仿真中重跑，使用 `replay export-lerobot` 导出训练轨迹，使用 `replay reflect` 生成待审阅的 ICL 反思草稿。[基准评测指南](docs/evaluation.md) · [回放与 ICL 指南](docs/icl-and-agents.md)

```bash
./scripts/bigsmall-harness bench list
./scripts/bigsmall-harness dev check
./scripts/bigsmall-harness safety verify-shield
```

## 中文文档

| 文档 | 内容 |
| --- | --- |
| [快速上手](docs/getting-started.md) | 安装、体检、离线测试与可选运行时 |
| [系统架构](docs/architecture.md) | 十层职责、数据流、隔离边界与协议 |
| [开发具身应用](docs/app-development.md) | 脚手架、配置、技能 DAG 与任务控制 |
| [驱动与策略](docs/drivers-and-policies.md) | 仿真、MoveIt、硬件插件和快慢双环 |
| [Web Studio](docs/web-studio.md) | 六个工作区、会话回放、API 与前端开发 |
| [Sim-to-Real 安全](docs/sim-to-real-safety.md) | 五级门禁、时钟域、安全边界与验证 |
| [插件开发](docs/plugin-guide.md) | Driver、Skill、Policy 的实现与注册 |
| [基准评测](docs/evaluation.md) | 离线回归、Exp 6、可比性检查和轨迹 |
| [ICL 与智能体](docs/icl-and-agents.md) | 冻结知识、工具、沙箱、MCP 与会话数据飞轮 |

[贡献指南](CONTRIBUTING.md) · [Apache-2.0 许可证](LICENSE)
