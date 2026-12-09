# BIGsmall-Harness：开源通用具身智能应用框架

**v1.3 泛化仿真场景套件** · Python 3.12 · Apache-2.0

BIGsmall-Harness 把本体驱动、在线感知、技能编排和快环策略组合成可常驻运行的具身应用。通过中文 Web Studio 提交自由自然语言任务、查看技能依赖、审批动作和回放会话。桌面机械臂工作站提供零 GPU 演练和 Franka Panda 的 MuJoCo EGL 三维仿真，两种底座都支持从扫描到抓取放置的完整流程。

**v1.3** 新增 Core 9 泛化仿真场景（单臂 6 + 双臂 3）、四维 OOD 域随机化、
零真值多目标 RGB-D、Dual-Franka 三视角与 MOKA 中央交接，以及 Exp 8/9/10
无混淆矩阵入口。详细规格见 [泛化仿真场景套件](docs/generalized-sim-suite.md)
与 [正式实验](docs/v1.3-experiments.md)。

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

同一应用还可切换 LIBERO、Isaac Sim、MoveIt 规划演练或锁定硬件替身。运行时和底座配置见 [样板应用教程](apps/tabletop_arm_workstation/README.md)。

## 用本机 Ollama 驱动 MuJoCo 三维搬运

在具备 EGL 的主机上准备同级 `../BIGsmall` 的隔离 Python 环境和场景资产。Ollama 默认监听 `127.0.0.1:11434`，示例使用已安装的 `qwen3-vl-research:8b-instruct-q8_0`。结束占用 7860 端口的零 GPU 演示后，从仓库根目录启动。

```bash
app_dir=apps/tabletop_arm_workstation
curl -fsS http://127.0.0.1:11434/api/tags
./scripts/bigsmall-harness studio --app "$app_dir/app.yaml" \
  --profile "$app_dir/profiles/mujoco_franka.yaml"
```

在「任务控制台」选择「大模型优先」，输入「麻烦先巡视桌面辨认方块的位置，随后把它捡起，安放在绿框内。」查看本地 Ollama 生成的中文规划摘要、五步技能依赖和实时搬运画面。打开在线感知叠层可看双帧估计的目标速度和定位误差上界。扰动演练可在接近动作审批前推动方块，随后查看 G3 拦截与 G4 恢复事件。[真实 MuJoCo 扰动演练](apps/tabletop_arm_workstation/README.md#演示网络延迟和目标移动)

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

System 2 慢环（0.2–2 Hz）分解任务、组织技能与重规划。System 1 快环（10–50 Hz）消费在线观测和当前子目标，输出逐步校验的控制动作。G3 根据观测陈旧度、在线几何误差、目标运动上界和预计执行时长拦截过期动作。G4 根据已提交的物理效果恢复受影响的技能子图，并跟踪 `completed_resubmissions`。仿真使用 `SIM_TIME_V1`，可通过 `hold()` 将模型推理和网络等待计入物理时间。故障配置留在仿真控制面，离线物理判定留在评测端。

[驱动与策略指南](docs/drivers-and-policies.md)覆盖四类硬件插件、ROS 2 规划桥、LeRobot/OpenVLA 适配协议及离线策略模拟器。第三方 Driver、Skill、Policy 可通过 Python entry point 注册。

## Sim-to-Real 与离线回归

| 阶段 | 用途 |
| --- | --- |
| `simulation` | 仿真运行，默认真机锁定 |
| `shadow` | 真实观测影子模式，只读验证 |
| `dry_run` | 规划预演或硬件替身，保持真机锁定 |
| `supervised` | 在现场门禁满足后逐项人工监督 |
| `guarded_auto` | 在现场门禁满足后有限自动运行，并校验不超过 500 ms 的急停看门狗 |

运行时默认 `REAL_MOTION_DISPATCH_ENABLED=false`、`HardwareExecutionGate=LOCKED`。真机入口仅接受 `MONO_REALTIME_V1`。慢环、快环、技能及 Studio 点动生成的动作均经过确定性 `SafetyShield`。故障注入和场景重置仅在 `simulation` 开放，其余阶段返回 HTTP `403` 并写入会话审计。[Sim-to-Real 安全规范](docs/sim-to-real-safety.md)

既有 `bench` 和 Exp 6 矩阵继续用于 Sim-in-the-Loop 故障注入、同条件对比、发布回归和轨迹审查。使用 `replay inspect` 检查应用会话，使用 `replay sim-repro` 重跑支持仿真复现的会话。含在线扰动记录的会话使用只读回放。仍可使用 `replay export-lerobot` 导出训练轨迹，使用 `replay reflect` 生成待审阅的 ICL 反思草稿。[基准评测指南](docs/evaluation.md) · [回放与 ICL 指南](docs/icl-and-agents.md)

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
| [开发具身应用](docs/app-development.md) | 脚手架、云边模型配置、动态技能 DAG 与任务控制 |
| [驱动与策略](docs/drivers-and-policies.md) | 仿真、MoveIt、硬件插件和快慢双环 |
| [Web Studio](docs/web-studio.md) | 实时画面、规划透视、在线故障注入、会话回放与 API |
| [Sim-to-Real 安全](docs/sim-to-real-safety.md) | 五级门禁、时钟域、安全边界与验证 |
| [插件开发](docs/plugin-guide.md) | Driver、Skill、Policy 的实现与注册 |
| [基准评测](docs/evaluation.md) | 离线回归、Exp 6、可比性检查和轨迹 |
| [ICL 与智能体](docs/icl-and-agents.md) | 冻结知识、工具、沙箱、MCP 与会话数据飞轮 |

[贡献指南](CONTRIBUTING.md) · [Apache-2.0 许可证](LICENSE)

## v1.4 全栈升级

v1.4 增加 M8 自适应路由、VLA 混合护栏、接触丰富协议、Sim2Real 四级安全门控、ModelRegistry、FleetGateway 与 7864 Web Studio。安全默认仍为 `REAL_MOTION_DISPATCH_ENABLED=false`、`HardwareExecutionGate=LOCKED`。详见 [docs/v1.4-acceptance-report.md](docs/v1.4-acceptance-report.md) 与 [docs/v1.4-release-notes.md](docs/v1.4-release-notes.md)。
