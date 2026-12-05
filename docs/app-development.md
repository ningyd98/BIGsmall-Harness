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

应用加载时校验 YAML 的键和值。 `skill_file`、`icl_package_dir` 和配置里的 `session_root` 相对应用 YAML 所在目录解析。用 `--profile` 修改驱动、传感器要求或安全策略。切换驱动名称时，新的 `driver` 配置整体替换旧值，以免带入旧后端参数。

技能用 `@skill` 声明输入、超时、前置条件、后置效果、备用技能与审批要求。技能生成 `ActionPayload` 交给运行时执行。通过在线观测确认后置效果，G4 才能提交相应的步骤。可参考 [样板配置](../apps/tabletop_arm_workstation/app.yaml) 和 [样板技能实现](../apps/tabletop_arm_workstation/skills.py)。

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
