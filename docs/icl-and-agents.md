# ICL 冻结知识包、工具沙箱、MCP 与安全红线

本文档说明 `BIGsmall-Harness` 的上下文学习（ICL）知识包生命周期管理、只读工具与安全代码沙箱、MCP 服务桥接以及硬件安全规范。

---

## 1. 哈希冻结 ICL 知识包（`KnowledgePackage`）

借鉴 `SenseNova-RoboRSI` 的可复现经验迭代范式，所有注入智能体的记忆文档、策略提示与任务经验均以**确定性、无时间戳的 SHA-256 冻结包**形式管理，杜绝实验过程中隐式漂移。

### 1.1 完整生命周期命令

```bash
# 1. 从源目录构建冻结知识包（可声明一条或多条记忆索引 "标题:相对路径.md"）
./scripts/bigsmall-harness icl build \
  --source ./knowledge_src \
  --destination ./icl_packages/v1 \
  --package-id bigsmall-libero-v1 \
  --memory "抓取失败恢复经验:memories/grasp_recovery.md" \
  --memory "时延漂移重观测策略:memories/clock_reobserve.md"

# 2. 严格校验包内每个文件的 SHA-256 完整性
./scripts/bigsmall-harness icl verify ./icl_packages/v1

# 3. 查看包的 manifest 摘要、哈希指纹与文件列表
./scripts/bigsmall-harness icl inspect ./icl_packages/v1

# 4. 将已校验的冻结包实例化到可写工作区（供离线反思/迭代修改）
./scripts/bigsmall-harness icl materialize \
  --workspace-record ./icl_workspaces/run1_record.json \
  ./icl_packages/v1 \
  ./icl_workspaces/run1_ws

# 5. 将迭代后的工作区重新冻结为新版本（自动记录 parent_manifest_sha256 溯源链）
./scripts/bigsmall-harness icl snapshot \
  --workspace-record ./icl_workspaces/run1_record.json \
  --package-id bigsmall-libero-v2 \
  ./icl_packages/v2
```

### 1.2 在线只读访问约束

运行时通过 `make_icl_tools()` 向智能体暴露的 ICL 检索工具全部带有 `@readonly` 标记：在线评测期间智能体**只能读取**冻结知识包，禁止原地改写；所有经验沉淀必须在离线反思阶段通过 `materialize` → 编辑 → `snapshot` 形成新版本指纹，确保 Round 0 与 Round 1 实验严格可复现。

---

## 2. 工具注册表、安全代码沙箱与 MCP 桥接

### 2.1 `Toolkit` 与 `@readonly` 契约

- `src/bigsmall_harness/tools/toolkit.py` 提供统一工具注册、参数模式校验与调用审计。
- 带有 `@readonly` 的工具可在不改变物理世界状态、不消耗运动安全额度的前提下，供规划器或边端反馈子代理安全调用。

### 2.2 `SafeCodeSandbox`（受限代码执行沙箱）

当规划器输出 `code_as_policy` 动作时，代码在 `src/bigsmall_harness/tools/sandbox.py` 中执行，强制满足：
- **AST 白名单检查**：禁止任意文件 I/O、子进程调用、网络请求、反射属性逃逸（如 `__subclasses__`、`__globals__`）及所有仿真真值关键字；
- **受限 `_safe_import`**：仅允许导入 `math` 与 `numpy`；
- 任何违规节点在执行前即被静态拒绝并记录审计日志。

### 2.3 stdio JSON-RPC 2.0 MCP 服务

`BIGsmall-Harness` 可作为标准 MCP（Model Context Protocol）服务器对外提供只读工具集，方便与外部 Agent 客户端或 IDE 集成：

```bash
./scripts/bigsmall-harness agent mcp-serve
```

---

## 3. 上下文压缩与边端视觉反馈

- **滚动历史压缩（`ContextEngine`）**：由 Agent YAML 中的 `compression_enabled` 与 `keep_recent_turns` 控制。保留最近 $k$ 轮完整多模态交互，将更早历史压缩为结构化状态摘要，在显著降低云端 Token 成本的同时维持长程任务记忆。
- **边端反馈子代理（`EdgeFeedbackVerifier`）**：由 `enable_edge_feedback` 控制，结合本地小模型（如 Ollama 4B/8B 视觉模型）在动作后快速核验末端执行效果，与 G4 `CompletedActionLedger` 联动避免误判与重复提交。

---

## 4. 工程质量与冻结审计工具

```bash
# 一键运行 Ruff 格式化检查 + Ruff Lint + 严格 Mypy + AST 零真值泄露审计
./scripts/bigsmall-harness dev check

# 单独运行 AST 零真值泄露审计
./scripts/bigsmall-harness dev leak-audit

# 为重要实验结果目录生成 SHA-256 冻结清单（防止后续被意外改动）
./scripts/bigsmall-harness dev freeze ./results/exp6_libero_world_clock/run-01 \
  --output ./results/exp6_libero_world_clock/run-01/freeze_manifest.json
```

---

## 5. 硬件安全红线（不可违背）

1. **真机默认永久锁定**：`REAL_MOTION_DISPATCH_ENABLED=false`，`HardwareExecutionGate=LOCKED`。
2. **严禁时间域混用**：任何标记为 `SIM_TIME_V1` 的时钟配置在真机控制入口均会被硬性拒绝。
3. **MoveIt 2 仅规划演练**：`MoveItDryRunAdapter` 严格校验 `sent_to_hardware == false` 且 `direct_moveit_execute_called == false`，绝不触发真实控制器执行。
4. **安全护栏不可绕过**：`SafetyShieldMiddleware` 位于执行链末端，不接受来自模型输出、提示词或配置文件的“绕过护栏”请求。
