# 三分钟开发具身应用

先按 [快速上手](getting-started.md) 安装主环境。脚手架会生成应用 YAML、一个只读技能、测试和使用说明。目标目录需为空。

```bash
./scripts/bigsmall-harness init apps/my_workstation --template arm-workstation
./scripts/bigsmall-harness app run --app apps/my_workstation/app.yaml '观察工作区'
./scripts/bigsmall-harness skill run check_workspace --app apps/my_workstation/app.yaml
.venv/bin/python -m pytest apps/my_workstation/tests -q
```

这组命令使用 `fake_arm` 完成首次观测。可以继续启动 Studio，将关键词绑定到生成的技能。

```bash
./scripts/bigsmall-harness studio --app apps/my_workstation/app.yaml
```

## 配置任务和技能

在脚手架生成的 `app.yaml` 末尾增加一个路由。一个多步任务可为后续步骤填写 `depends_on: [scan]`，并在 `inputs` 提供技能参数。

```yaml
mission_routes:
  - keywords: [检查工作台]
    steps:
      - step_id: scan
        skill_name: check_workspace
```

应用加载时校验 YAML 的键和值。`skill_file`、`icl_package_dir` 和配置里的 `session_root` 相对应用 YAML 所在目录解析。用 `--profile` 修改驱动、传感器要求或安全策略。切换驱动名称时，新的 `driver` 配置整体替换旧值，以免带入旧后端参数。

技能用 `@skill` 声明输入、超时、前置条件、后置效果、备用技能与审批要求。技能生成 `ActionPayload` 交给运行时执行。通过在线观测确认后置效果，G4 才能提交相应的步骤。可参考 [样板配置](../apps/tabletop_arm_workstation/app.yaml) 和 [样板技能实现](../apps/tabletop_arm_workstation/skills.py)。

## 接入自由自然语言规划

规划器根据指令、在线 `WorldState` 摘要、应用启用的技能契约和已挂载的冻结 ICL 摘要生成计划。`attach_camera_frame` 和所选模型的 `supports_vision` 同时开启时，模型还会收到最新在线相机图。规划器检查技能白名单、输入 Schema、依赖图和前置条件。模型输出未通过校验时，规划器将中文错误反馈给模型，最多尝试修复两次。

| `planning_mode` | 用途 |
| --- | --- |
| `llm_first` | 大模型优先。云端失败、超时或超出预算时尝试边端，本地样板直接使用已配置的 Ollama |
| `edge_only` | 仅请求边端模型 |
| `routes_first` | 应用默认值。先执行匹配规则，未命中时尝试模型规划 |
| `routes_only` | 只执行匹配规则。未匹配时报告任务失败 |

`allow_route_fallback` 默认为 `true`。模型不可用或修复后仍无法生成合法计划时，只有已匹配的规则才可接管，并记录 `planner_fallback` 事件。关闭此项可要求模型优先模式在模型失败时明确报错。模式变更会应用到后续规划，已生成的技能 DAG 继续按当前任务执行。

以下配置使用本机 Ollama 视觉模型。`base_url_env` 和 `model_env` 指定可用于覆盖配置的环境变量名。换用纯文本模型时将 `supports_vision` 设为 `false`。

```yaml
planning_mode: llm_first
allow_route_fallback: true
attach_camera_frame: true
models:
  - tier: edge
    provider: ollama
    base_url: http://127.0.0.1:11434
    base_url_env: BIGSMALL_OLLAMA_BASE_URL
    model: qwen3-vl-research:8b-instruct-q8_0
    model_env: BIGSMALL_OLLAMA_MODEL
    supports_vision: true
    disable_thinking: true
    json_mode: true
    timeout_s: 30
    max_latency_ms: 30000
```

`disable_thinking` 和 `json_mode` 分别向 Ollama 请求设置 `think: false` 和 `format: json`。云端可在同一个 `models` 列表中配置 `tier: cloud`、`provider: openai_compatible` 以及服务的 `base_url`、`model`、`api_key_env`。只需记录密钥环境变量名，令牌由运行进程读取。云端配置也可通过 `base_url_env` 和 `model_env` 引用部署环境变量。端点支持时，可用 `reasoning_effort` 指定推理强度。[MuJoCo 样板配置](../apps/tabletop_arm_workstation/profiles/mujoco_franka.yaml)

模型返回含 `reasoning_summary` 和 `steps` 的 JSON 对象。`reasoning_summary` 是一句简短的中文编排说明。每步包含 `step_id`、`skill_name`、`inputs` 和 `depends_on`。运行时通过 `mission_plan` 发布规划来源、模型名、耗时、Token 和修复次数，供 Studio 透视计划。

MuJoCo 的抓取与搬运姿态由技能读取当前 RGB-D 在线定位生成。目标运动估计和几何误差上界进入 G3 校验，已核验的效果进入 G4 账本。仿真注入参数和离线判定数据留在各自的操作或评测入口。技能提交的动作仍要通过安全护栏，并遵守应用的审批配置。可用 `hitl.require_all_actions` 在仿真验收时逐步审批，以便观察目标受扰后动作被拦截和重算的过程。[仿真操作台与接口](web-studio.md) · [逐步审批扰动演练](../apps/tabletop_arm_workstation/README.md#演示网络延迟和目标移动)

## 用常驻应用处理任务

`app run` 适合能单独完成的短任务。把带审批的任务提交给运行中的 `studio` 或 `app serve`，这样可在另一个终端处理审批。以下使用 [官方样板](../apps/tabletop_arm_workstation/README.md)，停止先前启动的脚手架 Studio 后执行。

```bash
./scripts/bigsmall-harness app serve --app apps/tabletop_arm_workstation/app.yaml
```

另开终端提交任务，查找 `pending_hitl` 里的 `request_id`，再将它代入审批命令。

```bash
./scripts/bigsmall-harness app send '把目标物体搬到目标区'
./scripts/bigsmall-harness app status
./scripts/bigsmall-harness app hitl '<request_id>' approve
./scripts/bigsmall-harness app status
```

CLI 还支持 `app pause`、`app resume`、`app cancel`、`app estop` 和 `app send --preempt`。指定非默认服务时，在操作命令上使用 `--server`。发布前先用零 GPU 运行链检查成功、拒绝、取消、急停和扰动恢复，再按 [Sim-to-Real 安全规范](sim-to-real-safety.md) 验证其他底座。
