# BIGsmall-Harness

**面向云边协同具身智能体的通用运行时、中间件与多后端评测框架（Harness）。**

本项目对标商汤开源框架 [`OpenSenseNova/SenseNova-RoboRSI`](https://github.com/OpenSenseNova/SenseNova-RoboRSI) 的分层交互协议、工具沙箱、哈希冻结 ICL 知识包与评测体系，并原生内建 **BIGsmall** 针对真实云边协同控制场景的四大核心能力：

1. **非暂停世界时钟（`SIM_TIME_V1` + `NetworkInjector`）**：云端模型推理与网络 RTT/丢包等待期间，物理仿真世界持续推进（真实执行 `hold()` 步进），而非暂停等待，直面动态世界中的时延与状态漂移问题。
2. **G3 观测-规划一致性门控（`ConsistencyGateMiddleware`）**：基于动作完成时刻的综合误差上界（几何定位误差 + 动态速度 × 观测陈旧度与执行时长），支持 `full`、`b3`、`no_uncertainty`、`no_time_validity` 四种消融模式。
3. **G4 效果依赖账本与局部恢复（`EffectRecoveryMiddleware`）**：通过 `CompletedActionLedger` 严格记录物理已验证的提交效果（保证 `completed_resubmissions == 0`），并在失败时由 `EffectDependencyPlanner` 仅重规划最小局部 DAG 子图，避免全盘重来。
4. **确定性安全护栏与硬件锁定（`SafetyShieldMiddleware` & `HardwareExecutionGate`）**：不可绕过的工作空间、速度、单步增量与急停约束；真机运动下发默认处于 `LOCKED` 状态，`SIM_TIME_V1` 禁止接入任何真机入口。

---

## 核心特性

- **零 Docker 跨环境进程隔离**：通过 `SubprocessBenchmarkHost`（独立 OS 进程组 + Bearer Token 本地回环 HTTP + `InteractionEnvelopeV1` 协议）桥接不同 Python/Conda/Omniverse 运行时，从进程边界上杜绝真值泄露。
- **零真值泄露双保险**：运行时隔离 + 静态 AST 审计（`dev leak-audit`），确保在线观测、门控、规划器与工具层绝不访问任何仿真器真值字段。
- **双轨动作原语与安全代码沙箱**：同时支持高层语义技能（`skill`）与底层连续控制（`eef_pose`、`directional_delta`、`action_chunk`、`code_as_policy`、`hold`、`observe`、`stop`）；`SafeCodeSandbox` 仅允许安全子集（`math` / `numpy`）并静态拦截非法符号。
- **哈希冻结 ICL 知识包**：支持确定性、无时间戳的 SHA-256 知识包构建、校验、实例化与演进快照（`parent_manifest_sha256` 溯源链），配套 `@readonly` 只读工具集与 stdio JSON-RPC 2.0 MCP 服务。
- **统一评测、可比性审计与轨迹可视化**：内置 `--dry-run` 预演、`--resume-from` 断点续跑、`ComparisonPolicy` 公平对比校验、Wilson 95% 置信区间汇总表、离线 HTML 审查页与 Rerun（`.rrd`）3D/时序回放。

---

## 系统架构

```mermaid
flowchart TB
    subgraph Agent["智能体运行时 (EmbodiedAgent)"]
        CE["ContextEngine<br/>滚动历史压缩"]
        PL["Planner<br/>OpenAI兼容 / 脚本 / Hold"]
        EF["EdgeFeedbackVerifier<br/>边端视觉反馈子代理"]
        TK["Toolkit & SafeCodeSandbox<br/>@readonly / MCP / ICL 只读工具"]
    end

    subgraph MW["BIGsmall 五层实时中间件链"]
        WC["1. WorldClockMiddleware<br/>SIM_TIME_V1 + 网络 RTT/丢包注入"]
        CG["2. ConsistencyGateMiddleware<br/>G3 观测-规划一致性门控"]
        ER["3. EffectRecoveryMiddleware<br/>G4 已完成账本 + 局部 DAG 恢复"]
        SS["4. SafetyShieldMiddleware<br/>工作空间/速度/急停硬护栏"]
        CS["5. CloudEdgeSchedulerMiddleware<br/>PCSC / ETEAC / AUTO + 预算控制"]
        WC --> CG --> ER --> SS --> CS
    end

    subgraph Proto["隔离传输边界 (InteractionEnvelopeV1 + Bearer HTTP)"]
        HOST["SubprocessBenchmarkHost<br/>独立进程组 / 零真值泄露边界"]
    end

    subgraph Envs["多后端适配器 (Env Registry)"]
        E1["fake_manipulation<br/>零 GPU 离线 CI"]
        E2["libero<br/>Py 3.11 隔离环境"]
        E3["bigsmall_franka<br/>MuJoCo EGL"]
        E4["ros2_moveit_dry_run<br/>ROS 2 Jazzy 仅规划"]
        E5["isaac_franka<br/>Isaac Sim 6.0 + 显存守卫"]
    end

    Agent --> MW --> Proto --> Envs
```

---

## 支持的多后端与运行环境

所有运行时路径与显存互斥策略统一声明在 [`configs/runtimes.yaml`](configs/runtimes.yaml)：

| 基准标识（`benchmark`） | 运行时 Profile | 默认传输方式 | 说明 |
| :--- | :--- | :--- | :--- |
| `fake_manipulation` | `core_harness`（Python 3.12） | `inprocess` | 确定性零 GPU 离线测试替身，用于快速单测与 CI |
| `libero` | `libero`（独立 Python 3.11 `.envs/libero`） | `subprocess` | LIBERO / LIBERO-PRO / LIBERO-Long++ 多步桌面操作基准 |
| `bigsmall_franka` | `bigsmall_mujoco`（同级 `../BIGsmall`） | `subprocess` | Franka Panda MuJoCo EGL 桌面 RGB-D 仿真基准 |
| `ros2_moveit_dry_run` | `ros2_moveit`（ROS 2 Jazzy + MoveIt 2） | `inprocess` | 仅规划无碰撞安全演练（严格保证 `sent_to_hardware=false`） |
| `isaac_franka` | `isaac_sim`（NVIDIA Isaac Sim 6.0） | `inprocess` | 跨后端无头 GPU 物理验证，内置 16 GB 显存冲突守卫 |

---

## 快速开始

### 1. 安装主控环境与质量体检

```bash
# 创建主控虚拟环境（Python >= 3.12）并安装依赖
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,observability]"

# 运行跨平台环境体检与安全边界检查
./scripts/bigsmall-harness env doctor

# 运行全套静态质量检查（Ruff 格式化/Lint + 严格 Mypy + AST 零真值泄露审计）
./scripts/bigsmall-harness dev check

# 运行自动化测试套件
.venv/bin/pytest -v
```

### 2. 配置 LIBERO 隔离环境（可选，用于 Exp 6）

```bash
# 一键安装独立 Python 3.11 环境（MuJoCo 3.1.6 / robosuite 1.4.1 / LIBERO 0.1.1）并拉取固定版本资产
bash benchmarks/libero/setup_libero_env.sh
```

### 3. 预览并运行 Exp 6（LIBERO 非暂停世界时钟 4 组对照矩阵）

```bash
# 查看所有已注册的基准后端
./scripts/bigsmall-harness bench list

# 无成本预演：验证 LIBERO 隔离进程、任务枚举与配置 SHA-256 指纹
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6 \
  --run-id dry-check \
  --dry-run

# 正式运行（需先设置云端 API 或本地 Ollama 兼容端点）
export OPENAI_BASE_URL="http://127.0.0.1:11434/v1"   # 或云端 OpenAI 兼容地址
export OPENAI_API_KEY="ollama"                       # 或对应 API Key

./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6 \
  --run-id run-01

# 汇总生成含 Wilson 95% 置信区间的 Markdown / JSON 评测报告
./scripts/bigsmall-harness bench matrix-report \
  --results-root results/exp6 \
  --run-id run-01 \
  --output-md results/exp6/run-01/report.md
```

---

## CLI 命令总览

统一入口脚本为 `./scripts/bigsmall-harness`（也可在激活 `.venv` 后直接调用 `bigsmall-harness`）：

| 命令组 | 常用子命令 | 作用 |
| :--- | :--- | :--- |
| `env` | `doctor`、`profile` | 检查各隔离运行时、GPU/磁盘状态与硬件安全边界；输出 profile 环境变量 |
| `bench` | `list`、`serve`、`eval`、`status`、`compare`、`trajectory`、`rerun`、`matrix-report` | 管理基准服务、运行单测/矩阵评测、可比性对比、导出 HTML 与 Rerun 轨迹、生成汇总报告 |
| `icl` | `build`、`verify`、`inspect`、`materialize`、`snapshot` | 构建、校验、查看、实例化与版本化快照哈希冻结 ICL 知识包 |
| `agent` | `mcp-serve` | 启动标准只读工具集的 stdio JSON-RPC 2.0 MCP 服务 |
| `dev` | `check`、`leak-audit`、`freeze`、`schemas` | 执行 Ruff/Mypy/AST 零真值泄露检查、生成目录冻结清单、导出 v1 JSON Schema |
| `safety` | `verify-shield`、`status` | 校验 `SafetyShield` 物理极限与 `HardwareExecutionGate` 锁定状态 |

---

## 仓库目录结构

```text
BIGsmall-Harness/
├── README.md                      # 项目总览（中文）
├── docs/                          # 专题中文文档
│   ├── getting-started.md         # 环境搭建、隔离运行时与排错指南
│   ├── architecture.md            # 系统架构、协议契约与五层中间件设计
│   ├── evaluation.md              # 评测流程、Exp 6 实验矩阵与轨迹可视化
│   └── icl-and-agents.md          # ICL 冻结知识包、沙箱工具、MCP 与安全红线
├── benchmarks/libero/             # LIBERO 独立 Python 3.11 环境可复现安装脚本
├── configs/
│   ├── runtimes.yaml              # 多后端隔离运行时与 16 GB 显存互斥策略
│   ├── agents/                    # Agent 配置文件（离线/脚本/Exp 6 四组对照）
│   ├── matrices/                  # 实验矩阵配置（exp6_libero_world_clock.yaml）
│   └── schemas/                   # 自动导出的 v1 规范 JSON Schema
├── scripts/bigsmall-harness       # 统一 CLI 启动脚本
├── src/bigsmall_harness/          # 核心源码（core / schemas / protocols / middleware / tools / runtime / icl / envs / evaluation / devtools）
└── tests/                         # 单元与跨进程集成测试套件
```

---

## 文档导航

- [快速上手与环境配置指南](docs/getting-started.md)：主控环境、LIBERO 隔离环境、跨仓桥接、国内镜像加速与 `env doctor` 排错
- [系统架构、协议与中间件设计](docs/architecture.md)：7 层解耦架构、`InteractionEnvelopeV1`、零真值泄露边界与五层中间件数学约束
- [基准评测、Exp 6 矩阵与轨迹可视化](docs/evaluation.md)：矩阵评测、断点续跑、`ComparisonPolicy`、Wilson 95% CI 报告与 HTML/Rerun 回放
- [ICL 冻结知识包、工具沙箱与安全红线](docs/icl-and-agents.md)：SHA-256 知识包生命周期、`SafeCodeSandbox`、MCP 服务与硬件锁定规范

---

## 安全红线说明

- 本仓库默认且强制运行于仿真模式（`RUNTIME_PROFILE=simulation`、`REAL_MOTION_DISPATCH_ENABLED=false`、`HardwareExecutionGate=LOCKED`）。
- MoveIt 2 适配器仅执行无碰撞规划验证（`sent_to_hardware=false`、`direct_moveit_execute_called=false`），不会向实体机械臂发送任何控制指令。
- 所有仿真时钟策略（`SIM_TIME_V1`）在真机入口处一律拒绝，避免时间域混淆引发物理风险。
