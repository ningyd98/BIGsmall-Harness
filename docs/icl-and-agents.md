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

## 6. 从会话故障回到仿真和知识包

应用会话保存在 `sessions/<应用目录>/<session_id>/`。官方样板使用 `sessions/tabletop_arm_workstation/`。在 Studio「会话与回放」读取会话 ID，也可在应用的会话目录中查找 `events.jsonl`。以下示例中，先在样板完成包含实际移动的搬运任务，并将会话目录名替换为刚才的 ID。

```bash
session_dir='sessions/tabletop_arm_workstation/<session_id>'
./scripts/bigsmall-harness replay inspect "$session_dir"
./scripts/bigsmall-harness replay sim-repro "$session_dir" --output-root sessions/reproductions
./scripts/bigsmall-harness replay export-lerobot "$session_dir" \
  --output results/tabletop-dataset --format auto
```

- `inspect` 显示任务状态和首次失败、G3 或安全拦截的事件序号，可与 Studio 时间线互查。
- `sim-repro` 使用本地 `fake_arm` 重新执行记录中的任务、种子和支持的样板扰动，生成新的会话。用 `--app <app.yaml>` 提供受信任的本地自定义技能与配置。对其他来源驱动的复现是安全仿真投影，设备动力学和外部推理结果可能不同。
- `export-lerobot` 接受一个或多个会话目录。训练样本来自成功任务中的已执行动作，或执行了人工修改且满足导出条件的任务。只读扫描或单纯的审批事件不会产生动作样本。

### LeRobot v2.1 目录及格式

输出包括 `meta/info.json`、`meta/tasks.jsonl`、`meta/episodes.jsonl`、`data/chunk-000/episode_*` 与 `images/` 多视角 PNG 目录。`meta/provenance.jsonl` 记录真实时间、动作、所属技能步骤和参考观测。动作标签按来源驱动映射为末端绝对 XYZ（米）和夹爪指令。G4 核验失败的尝试和无法映射为单步目标的动作会跳过。名义时间轴按动作样本生成。训练前应检查相机、状态特征和动作编码是否与目标模型一致。

`auto` 在安装 PyArrow 时生成 Parquet，否则生成 JSONL。可通过以下命令安装可选依赖，之后显式指定 `--format parquet`。使用与 v2.1 匹配的读取器或按官方方式迁移数据。JSONL 是同布局交换格式，需按 `meta/info.json` 转换为 Parquet 或调用 LeRobot 数据集写入接口后用于原生训练。[LeRobot 官方数据集迁移指南](https://huggingface.co/docs/lerobot/main/en/porting_datasets_v3)

```bash
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e '.[dataset]'
```

### 从反思草稿建立知识包新版本

对有失败或保护拦截事件的会话运行 `reflect`。可传入多个会话，按 G3、G4、Safety 和技能失败汇总。以下流程先生成供人工审阅的草稿，随后把通过核对的内容并入已索引的恢复经验。

```bash
work_root=$(mktemp -d)
failure_session='sessions/tabletop_arm_workstation/<失败或扰动会话ID>'
./scripts/bigsmall-harness replay reflect "$failure_session" \
  --output "$work_root/reflection.md"
./scripts/bigsmall-harness icl materialize \
  --workspace-record "$work_root/workspace.json" \
  apps/tabletop_arm_workstation/icl_package "$work_root/workspace"
```

审查 `reflection.md` 中引用的事件、失败归因和建议。把审核通过的经验编辑到 `$work_root/workspace/recovery.md`，再冻结并核对父清单指纹。

```bash
./scripts/bigsmall-harness icl snapshot --workspace-record "$work_root/workspace.json" \
  --package-id tabletop-workstation-v2 "$work_root/icl_package_v2"
./scripts/bigsmall-harness icl verify "$work_root/icl_package_v2"
./scripts/bigsmall-harness icl inspect "$work_root/icl_package_v2"
```

将应用配置中的 `icl_package_dir` 指向新包后重启，Studio「系统与知识包」会显示新标识和清单指纹。[Studio 操作入口](web-studio.md)
