# 参与贡献

欢迎贡献具身应用样板、仿真后端、Driver、Skill、Policy、测试和中文文档。新增插件可先阅读 [第三方插件开发](docs/plugin-guide.md)。报告问题时请提供应用配置、驱动、时间域、复现命令、预期与实际行为，以及相关的会话事件序号。提交日志、相机画面或轨迹前，清理密钥和现场敏感数据。

## 本地开发与验证

使用 Python 3.12 和 Node 18。以下命令在仓库根目录执行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -e '.[dev,studio,observability]'
./scripts/bigsmall-harness dev check
./scripts/bigsmall-harness safety verify-shield
.venv/bin/python -m pytest -v -m 'not libero and not moveit and not isaac and not bigsmall_mujoco'
```

`dev check` 执行 Ruff 格式检查、Ruff lint、严格 Mypy 和 AST 真值泄露审计。离线测试可以启动回环服务。需要外部模拟器或 ROS 的测试用 `libero`、`isaac`、`bigsmall_mujoco` 或 `moveit` 标记。新增 Schema 或修改协议后执行 `./scripts/bigsmall-harness dev schemas`，检查导出差异并保持既有 v1 消息与 CLI 兼容。

改动前端后验证构建，静态产物位于 `src/bigsmall_harness/studio/static/`。

```bash
cd studio-web
npm ci --registry=https://registry.npmmirror.com
npm run build
```

## 提交变更

1. 将一次改动聚焦在一项行为或一组紧密相关的模块，并使用独立分支提出 Pull Request。
2. 说明变更动机、可复现的验证命令及结果。涉及后端的改动请注明验证底座、发布阶段和真机锁定状态。
3. 保留已有 `bench`、Exp 6 配置和评测口径。独立应用会话、实验产物、私有凭证和机器特定路径留在本地。
4. 驱动或控制面变更须遵守 [Sim-to-Real 安全规范](docs/sim-to-real-safety.md)，并覆盖拒绝、急停和资源清理路径。严禁将仿真器真值引入在线规划、感知或策略。
5. 新能力应同步更新中文文档和可运行示例，使用 [Apache-2.0 许可证](LICENSE) 提交贡献，并保留已有授权声明。

[CI 工作流](.github/workflows/ci.yml) 验证 Python 3.12 静态质量、仅回环网络的离线 pytest 和 Node 18 Studio 构建。
