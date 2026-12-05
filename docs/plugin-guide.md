# 开发第三方 Driver、Skill 和 Policy 插件

将插件作为独立的 Python 包安装到 Harness 主控环境，在插件的 `pyproject.toml` 注册入口。在真实后端依赖较重时，可先用同进程 fake driver 验证插件发现、输入契约和安全拒绝。

```toml
[project.entry-points."bigsmall_harness.drivers"]
community_arm = "example_harness_plugin.driver:create_driver"

[project.entry-points."bigsmall_harness.skills"]
inspect_fixture = "example_harness_plugin.skills:inspect_fixture"

[project.entry-points."bigsmall_harness.policies"]
fixture_servo = "example_harness_plugin.policy:create_policy"
```

示例中的 `example_harness_plugin` 是插件包自身的模块名。Driver 与 Policy 按入口名注册，实例化所选条目时加载。Skill 发现时导入已登记入口，注册名由 `@skill(name=...)` 决定。为已发布条目使用稳定的唯一名称。Python 插件和应用 `skill_file` 可以执行普通 Python，应只安装和加载受信任的包。

## Driver

实现 [EmbodimentDriver](../src/bigsmall_harness/drivers/base.py) 并让工厂返回实例。接收应用传给工厂的 `stage`、`safety_limits`、`adapter_kwargs`、`transport`、`task_id` 和 `seed`，根据驱动能力验证选项。通过 `driver.name: community_arm` 选用。

- `capabilities` 声明自由度、频率、相机、动作和阶段。 `health` 提供连接、时钟、急停和看门狗状态。
- `read_observation` 和 `query` 提供在线可读状态。支持仿真复现且可确定性重置的驱动可覆盖 `start_benchmark_episode`。
- 动作、保持和停止入口必须贯彻安全约束。硬件插件应继承 [BaseHardwareDriver](../src/bigsmall_harness/drivers/hardware/base_hardware.py) 并复用其门禁和看门狗。实现断开与急停时还应释放设备连接或阻断运动。
- 仿真器的 oracle 和私有状态留在评测后端。异构解释器接入应保留虚拟环境 Python 软链接，并给隔离进程设置仓库 `src/` 的 `PYTHONPATH`。

## Skill

`@skill` 修饰的函数接收 `SkillContext` 与通过输入 Schema 验证的参数，并产出一条或多条 `ActionPayload`。可使用 [脚手架技能](../src/bigsmall_harness/devtools/scaffold.py) 和 [官方样板技能](../apps/tabletop_arm_workstation/skills.py) 作为参考。

```python
from collections.abc import Iterable
from typing import Any

from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillContext, skill


@skill(name="inspect_fixture", preconditions=("scene_ready",))
def inspect_fixture(
    context: SkillContext, inputs: dict[str, Any]
) -> Iterable[ActionPayload]:
    yield ActionPayload(
        action_id=f"fixture-{context.observation.observation_id}",
        kind="observe",
    )
```

在应用 YAML 的 `skills` 列表启用技能，并用 `mission_routes` 串联。通过在线反馈定义前置条件、后置效果和备用技能，需要人工审批的动作显式声明 `requires_hitl=True`。只读工具可经 `SkillContext` 调用。效果确认和下发均由应用运行时处理。

## Policy

实现 [FastPolicy](../src/bigsmall_harness/policies/base.py) 的 `predict(PolicyRequest)`，返回单动作、动作块、完成或错误状态之一。声明输入与频率能力，在 `reset()` 丢弃过期动作，在 `close()` 释放连接。只从在线观测、世界状态和当前子目标推断。动作的 G3 与 SafetyShield 检查由应用运行时执行。

将 `fixture_servo` 配置为应用 `policies[].name`，在 `options` 提供工厂关键字参数。运行下面的命令确认发现和加载。

```bash
./scripts/bigsmall-harness driver list
./scripts/bigsmall-harness driver inspect community_arm
./scripts/bigsmall-harness skill inspect inspect_fixture --app apps/my_workstation/app.yaml
./scripts/bigsmall-harness policy list
./scripts/bigsmall-harness dev check
```

提交示例前覆盖正常观测、无效输入、过期反馈、急停和关闭资源的路径。参见 [应用开发指南](app-development.md) 和 [贡献指南](../CONTRIBUTING.md)。
