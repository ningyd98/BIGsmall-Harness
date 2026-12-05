# 系统架构、协议与中间件设计

本文档说明 `BIGsmall-Harness` 的模块化分层设计、跨进程零真值泄露通信协议以及五层云边协同实时中间件的内部机制。

---

## 1. 七层解耦架构

整个源码位于 `src/bigsmall_harness/`，各子包职责清晰、单向依赖，不耦合外部业务仓库：

| 层级 | 目录 | 核心职责 |
| :--- | :--- | :--- |
| **1. 核心原语层** | `core/` | 独立实现的时间域时钟（`clock.py`）、网络延迟与丢包注入（`network.py`）、G3 观测证据建模（`evidence.py`）、G4 效果账本与 DAG 恢复（`recovery.py`）、确定性安全护栏（`safety.py`）与 Wilson 置信区间统计（`statistics.py`） |
| **2. 协议模型层** | `schemas/` | 基于 Pydantic v2 定义 `BenchmarkManifestV1`、`InteractionEnvelopeV1`、`EpisodeResultV1`、`ObservationPayload`、`ActionPayload` 等规范数据结构，可导出至 `configs/schemas/*.v1.json` |
| **3. 跨进程传输层** | `protocols/` | 提供 `BenchmarkClient`、`EnvelopeDispatcher`、`BenchmarkHttpServer`（Bearer Token 本地回环 HTTP）、`SubprocessBenchmarkHost`（独立进程组启动与清理）及子进程入口 `worker_entry.py` |
| **4. 实时中间件层** | `middleware/` | 在 `EmbodiedAgent` 与底层基准之间串联五层可插拔中间件，统一拦截观测、动作与恢复流 |
| **5. 工具与沙箱层** | `tools/` | `Toolkit` 工具注册表、`@readonly` 契约装饰器、AST + 受限导入 `SafeCodeSandbox`、`ToolkitMcpServer`（stdio JSON-RPC 2.0 MCP 桥接） |
| **6. 运行时与知识层** | `runtime/`、`icl/` | `EmbodiedAgent` 主循环、`ContextEngine` 滚动历史压缩、多种规划器（`HoldPlanner`、`ScriptedPickPlacePlanner`、`OpenAICompatPlanner`、`EdgeFeedbackVerifier`）以及 SHA-256 哈希冻结 `KnowledgePackage` |
| **7. 后端与评测层** | `envs/`、`evaluation/`、`devtools/` | 五类基准适配器注册表、矩阵评测执行器、可比性策略校验、HTML/Rerun 轨迹导出、环境体检与 AST 零泄露审计器 |

---

## 2. 跨进程零真值泄露边界

为保证智能体在在线决策阶段**绝不能接触仿真器内部真值**（如物体精确 3D 坐标、关节精确真值 `qpos`/`qvel`、故障注入真值或成功判定 Oracle），`BIGsmall-Harness` 设立了双层隔离机制：

### 2.1 结构隔离（运行时）

- 基准适配器运行在独立的操作系统进程组中（`SubprocessBenchmarkHost`），与主控智能体进程内存空间完全隔离。
- 跨进程通信严格经过本地回环 HTTP 接口（随机端口 + Bearer Token 鉴权），只允许交换经过 Schema 校验的 `InteractionEnvelopeV1` 报文。
- 在线 `ObservationPayload` 仅包含视觉帧（如 `agentview_rgb`、`eye_in_hand_rgb`）、合法遥测状态与仿真时间戳；任务成功判定（如 LIBERO BDDL `check_success()`）仅在回合结束或离线评测汇总阶段输出至 `EpisodeResultV1`。

### 2.2 静态审计（开发期 / CI）

- `./scripts/bigsmall-harness dev leak-audit` 使用 Python AST 扫描全部在线决策模块（`runtime/`、`middleware/`、`tools/` 等），一旦检测到对禁用真值字段（如 `oracle_label`、`object_position_m`、`qpos`、`qvel`、`ground_truth`、`fault_injection_truth`、`gt_top_center`）的属性访问或下标读取，检查立即失败。

### 2.3 规范 JSON Schema 导出

所有 v1 协议 Schema 均由代码单一事实源自动生成，可随时重新同步：

```bash
./scripts/bigsmall-harness dev schemas
```

生成文件位于：
- `configs/schemas/benchmark_manifest.v1.json`
- `configs/schemas/interaction_envelope.v1.json`
- `configs/schemas/episode_result.v1.json`

---

## 3. 五层实时中间件执行链

每个控制回合中，动作与观测按以下顺序穿过五层中间件：

### 3.1 `WorldClockMiddleware`（非暂停世界时钟 + 网络注入）
- 维护统一仿真时间域 `SIM_TIME_V1`。
- 当 `pause_world_during_thinking: false` 时，系统记录云端推理耗时与 `NetworkInjector` 生成的可复现种子化 RTT/丢包等待时长，并在下发新动作前向仿真后端显式发送 `hold(duration_s)`，使物理世界在等待思考期间真实演化。
- 当 `pause_world_during_thinking: true` 时（用于 Exp 6 对照基线），世界在模型推理期间暂停，便于定量剥离“世界不停顿”带来的成功率退化。

### 3.2 `ConsistencyGateMiddleware`（G3 观测-规划一致性门控）
- 在动作执行前评估规划所依赖的观测是否仍然有效，核心判据为完成时刻误差上界：
  $$\epsilon_{\text{geom}} + v_{\text{motion}} \cdot (\Delta t_{\text{age}} + \Delta t_{\text{exec}}) \le \epsilon_{\text{allowed}}$$
- 支持四种消融模式用于学术对照实验：
  - `full`：完整几何误差 + 时效漂移联合门控；
  - `b3`：基线固定阈值模式；
  - `no_uncertainty`：消融几何不确定度项；
  - `no_time_validity`：消融观测陈旧度与执行时长项。
- 门控不通过时拦截陈旧动作并触发重观测或边端降级，避免基于过期画面盲目执行。

### 3.3 `EffectRecoveryMiddleware`（G4 效果依赖账本与局部恢复）
- `CompletedActionLedger` 记录所有已通过物理状态验证提交的效果节点，严格保证 **已完成子任务零重复提交（`completed_resubmissions == 0`）**。
- 当某一步骤执行失败或环境被扰动破坏前置条件时，`EffectDependencyPlanner` 根据动作前/后置效果依赖图（DAG）计算最小局部恢复子图，而不是机械重启整条任务链。

### 3.4 `SafetyShieldMiddleware`（确定性安全护栏）
- 位于执行链最底端、不可由规划器或大模型绕过。
- 强制校验末端工作空间包络、最大线/角速度、单步增量上限（`directional_delta` / `eef_pose`）与急停标志；任何越界或非法绕过请求都会被确定性拦截并记录安全审计事件。
- 在真机入口处拒绝 `SIM_TIME_V1` 与未解锁的硬件下发请求。

### 3.5 `CloudEdgeSchedulerMiddleware`（云边协同调度与预算控制）
- 支持 `CLOUD_ONLY`、`PCSC`、`ETEAC`、`AUTO` 等协同模式。
- 实时追踪 `max_cloud_calls` 与 `max_tokens` 预算上限；超限时自动抑制云端调用并切换至边端策略或安全停止。

---

## 4. 双轨动作原语（`ActionPayload`）

`ActionPayload` 统一兼容高层符号控制与底层连续动作，适配多种具身模型与仿真器：

| 轨道 | `kind` 类型 | 适用场景 |
| :--- | :--- | :--- |
| **高层语义轨** | `skill` | 具身任务级技能调用（如 `pick`、`place`、`open`） |
| **连续控制轨** | `eef_pose`、`directional_delta`、`action_chunk` | 末端绝对/增量控制及多步动作块（支持 Chunk 长度 $L \ge 1$，可直接驱动 LIBERO 连续控制接口） |
| **代码策略轨** | `code_as_policy` | 在 `SafeCodeSandbox` 内执行受限 Python 逻辑并生成可执行动作序列 |
| **时序/元控制** | `hold`、`observe`、`stop` | 世界时钟步进等待、主动重新观测（配合 G3 门控）与回合终止 |
