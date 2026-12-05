# 系统架构、数据流与隔离边界

[项目首页的十层架构图](../README.md#十层架构) 展示了数据与控制关系。源码位于 [src/bigsmall_harness](../src/bigsmall_harness)。

| 层 | 模块 | 责任 |
| --- | --- | --- |
| 控制面 | `cli.py`、`studio/` | 下发与控制任务，显示安全状态、相机和会话 |
| 应用运行时 | `app/` | 装载 `AppSpec`，管理 `EmbodiedApp`、任务队列、事件和人工审批 |
| 慢环规划 | `runtime/`、`models/` | `EmbodiedAgent`、历史压缩、边端效果核验、云边模型网关及降级 |
| 技能与工具 | `skills/`、`tools/`、`icl/` | 技能 DAG、效果契约、只读工具、受限代码沙箱、MCP、冻结知识包 |
| 快环策略 | `policies/` | 单步或动作块预测、视觉伺服、HTTP VLA、双频调度 |
| 在线感知 | `perception/` | `SensorBus`、时间戳、在线场景图、`WorldState` 与误差估计 |
| 实时中间件 | `middleware/` | 世界时钟、G3、G4、确定性安全护栏及云边调度 |
| 核心与协议 | `core/`、`schemas/`、`protocols/` | 时钟域、发布门禁、Pydantic 消息、隔离工作进程与 Bearer HTTP |
| 具身本体驱动 | `drivers/`、`envs/` | HAL、原有基准适配器桥接、ROS 2 规划与硬件插件 |
| 验证和回放 | `evaluation/`、`replay/`、`devtools/` | 矩阵评测、会话分析、仿真复现、数据导出、质量与真值审计 |

## 从任务到动作

1. CLI 或 Studio 把自然语言指令送入 `EmbodiedApp`。样板使用 YAML 中的 `mission_routes` 将关键词映射到技能 DAG。慢环模型也可将目标拆解为步骤或快环子目标。
2. 驱动读出在线相机和本体观测。感知管线生成带观测标识、时钟域与不确定度的 `WorldState`，提供给规划器、技能和快环。
3. 快环或技能生成 `ActionPayload`。需要审批的动作由 HITL 暂停，继续执行时仍须检查当前证据与安全限制。每一步快环动作均重新走门禁。
4. 执行反馈进入 G4 账本。只有经在线反馈验证的效果才被提交，失败时由依赖关系决定需要重跑的子图。
5. 运行时把任务、观测、审批、动作反馈和安全判定写入会话。Studio 从同一事件模型读取时间线。

## 五层实时中间件

| 中间件 | 判据和行为 |
| --- | --- |
| `WorldClockMiddleware` | 在模型推理或网络注入的等待期显式 `hold()`，使仿真世界推进。Exp 6 保留暂停世界对照组 |
| `ConsistencyGateMiddleware` | G3 按动作完成时刻校验误差上界。将几何误差与运动速度上界乘以观测年龄、预计执行时长之和，再与阈值比较。保留 `full`、`b3`、`no_uncertainty`、`no_time_validity` |
| `EffectRecoveryMiddleware` | G4 用 `CompletedActionLedger` 去重，用 `EffectDependencyPlanner` 选择局部恢复子图，并跟踪 `completed_resubmissions` |
| `SafetyShieldMiddleware` | 验证工作空间、速度、增量与急停，拒绝超限命令 |
| `CloudEdgeSchedulerMiddleware` | 根据协作模式、云端调用额度和 Token 预算安排云边请求 |

## 协议与在线观测边界

异构后端可由 `SubprocessBenchmarkHost` 启动独立进程组，经 Bearer Token 保护的回环 HTTP 发送 `InteractionEnvelopeV1`。隔离进程可使用自己的 Python、渲染与机器人依赖。本机零 GPU 假环境可直接在主进程运行。

在线模型与策略读取标准化观测、相机、本体信息和估计误差。仿真器内部物体状态、扰动真值与成功判定 Oracle 留在私有评测接口。 `dev leak-audit` 用 AST 规则扫描在线模块，配合协议字段约束守住边界。贡献者应保留 [v1 JSON Schema](../configs/schemas/) 的兼容性，并在修改 Schema 后运行 `./scripts/bigsmall-harness dev schemas`。

`SIM_TIME_V1` 是仿真物理时间，兼容评测也识别 `WALL_TIME_V1`。真机入口使用 `MONO_REALTIME_V1` 计算期限和看门狗。比较证据时必须保留同一时间域。[时钟与发布门禁详情](sim-to-real-safety.md)
