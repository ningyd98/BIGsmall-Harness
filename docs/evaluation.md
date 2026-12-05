# 基准评测、Exp 6 实验矩阵与轨迹可视化

Sim-in-the-Loop 验证用于发布前回归。保留原有 `bench` 单用例和矩阵流程，可注入扰动、审计对比条件并导出轨迹。应用会话的事故分析和训练数据导出见 [回放与 ICL](icl-and-agents.md)。

---

## 1. 查看已注册后端与离线快速演练

```bash
# 查看当前注册的所有基准后端及其元信息
./scripts/bigsmall-harness bench list

# 使用内置零 GPU 假环境运行一次快速端到端评测
./scripts/bigsmall-harness bench eval \
  --benchmark fake_manipulation \
  --agent-config configs/agents/scripted_full.yaml \
  --results-root results/smoke \
  --run-id fake-01 \
  --task fake_pick_place \
  --seed 0
```

如需以独立服务进程方式暴露某个基准供远程/多客户端调用：

```bash
export BIGSMALL_BENCH_TOKEN="your-secret-token"
./scripts/bigsmall-harness bench serve \
  --benchmark libero \
  --adapter-kwargs-json '{"suite": "libero_spatial", "camera_size": 128}' \
  --host 127.0.0.1 \
  --port 18080 \
  --token-env BIGSMALL_BENCH_TOKEN
```

---

## 2. Exp 6：LIBERO 非暂停世界时钟 4 组对照矩阵

[Exp 6 默认矩阵](../configs/matrices/exp6_libero_world_clock.yaml)定义了 5 个 `libero_spatial` 任务 × 2 组随机种子 × 4 组对照 Agent = **40 个评测用例**，并在物理环境中注入 `object_shift` 扰动，用于量化评估“非暂停世界时钟 + 网络延迟”下云边协同中间件的收益：

| Agent 配置文件 | 世界时钟行为 | 网络 RTT / 丢包 | 协同与中间件配置 |
| :--- | :--- | :--- | :--- |
| `exp6_pause_cloud_only.yaml` | 思考时**暂停**世界 | `0 ms` / `0%` | 纯云端基线（`CLOUD_ONLY`），关闭门控/恢复/压缩 |
| `exp6_world_clock_cloud_only.yaml` | 思考时世界**继续运行** | `300 ms` / `1%` | 纯云端基线（`CLOUD_ONLY`），直接暴露在时延漂移下 |
| `exp6_bigsmall_lite.yaml` | 思考时世界**继续运行** | `300 ms` / `1%` | `ETEAC` + 历史压缩 + **G3 一致性门控（`full`）** |
| `exp6_bigsmall_full.yaml` | 思考时世界**继续运行** | `300 ms` / `1%` | `ETEAC` + 历史压缩 + 边端视觉反馈 + **G3 门控 + G4 局部恢复** |

### 2.1 无成本预演（`--dry-run`）

在正式消耗 API 额度或 GPU 算力前，先执行 `--dry-run` 启动真实 LIBERO 隔离进程，校验所有任务名称、BDDL 自然语言指令与各 Agent 配置的 SHA-256 指纹：

```bash
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6_libero_world_clock \
  --run-id dry-01 \
  --dry-run
```

### 2.2 接入模型并启动正式评测

默认矩阵的 Agent YAML 使用 `OpenAICompatPlanner`，按配置里的 `model`、`base_url` 和 `api_key_env` 访问视觉模型。先在环境中设置配置所需的 `OPENAI_API_KEY`，再启动该矩阵。使用 Ollama 时可直接采用下节的本机矩阵。

```bash
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6_libero_world_clock \
  --run-id run-01
```

### 2.3 使用已配置的本机校准矩阵

[本机 Ollama 矩阵](../configs/matrices/exp6_libero_world_clock_local.yaml)使用四份 `exp6_local_*.yaml`、两路 256×256 像素相机、20 Hz 控制频率及独立运行预算。配置显式指向本机 Ollama 的 `gemma4-research:12b-it-qat` 和 LIBERO 安全策略。使用独立结果目录和运行 ID，保留该矩阵与默认矩阵各自的运行口径。

```bash
export OLLAMA_API_KEY=ollama
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock_local.yaml \
  --results-root results/exp6_libero_world_clock_local \
  --run-id dry-local-01 \
  --dry-run
```

### 2.4 查询运行进度与断点续跑

```bash
# 查看当前批次完成进度与各用例状态
./scripts/bigsmall-harness bench status \
  --results-root results/exp6_libero_world_clock \
  --run-id run-01

# 如中途中断，可从已完成目录无缝续跑未完成用例
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6_libero_world_clock \
  --run-id run-02 \
  --resume-from results/exp6_libero_world_clock/run-01
```

---

## 3. 汇总统计报告与公平可比性审计

### 3.1 生成矩阵汇总报告（含 Wilson 95% 置信区间）

```bash
./scripts/bigsmall-harness bench matrix-report \
  --results-root results/exp6_libero_world_clock \
  --run-id run-01 \
  --output-md results/exp6_libero_world_clock/run-01/report.md
```

汇总表遵循**全分母口径（Full-Denominator Reporting）**，自动输出：
- 各条件成功率及 Wilson 95% 置信区间；
- 平均仿真时长、云端调用次数、Token 消耗与安全拦截统计；
- G3 门控拦截数、G4 恢复次数与 `completed_resubmissions` 检查结果。

### 3.2 严格双用例对比（`ComparisonPolicy`）

先从 `bench status` 找出用例 ID，并赋给示例中的 `left_case` 和 `right_case`。对比前，框架会核验基准版本、任务列表、随机种子、扰动模式与安全策略指纹。

```bash
./scripts/bigsmall-harness bench compare \
  --results-root results/exp6_libero_world_clock \
  --left-run run-01 --left-case "$left_case" \
  --right-run run-01 --right-case "$right_case"
```

---

## 4. 离线 HTML 与 Rerun 轨迹可视化

每次评测在 `cases/<case_id>/` 下产出 `trace/events.jsonl` 与 `result.json`。将目标用例 ID 赋给下面示例中的 `case_id`。

### 4.1 导出离线单页 HTML 轨迹审查器

命令将文件写入 `--output` 指定的目录。直接在浏览器打开该目录的 `index.html` 即可回看记录中的相机画面、规划事件、G3 门控判据、G4 账本状态与安全护栏判定：

```bash
./scripts/bigsmall-harness bench trajectory \
  --events results/exp6_libero_world_clock/run-01/cases/"$case_id"/trace/events.jsonl \
  --result-json results/exp6_libero_world_clock/run-01/cases/"$case_id"/result.json \
  --output results/exp6_libero_world_clock/run-01/cases/"$case_id"/trajectory
```

### 4.2 导出 Rerun（`.rrd`）时序与多视角回放文件

```bash
./scripts/bigsmall-harness bench rerun \
  --events results/exp6_libero_world_clock/run-01/cases/"$case_id"/trace/events.jsonl \
  --result-json results/exp6_libero_world_clock/run-01/cases/"$case_id"/result.json \
  --output results/exp6_libero_world_clock/run-01/cases/"$case_id"/trajectory.rrd
```

导出后可使用 `rerun trajectory.rrd` 交互式查看相机帧、仿真时间轴与各类指标曲线。
