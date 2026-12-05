"""内置驱动与社区驱动插件发现。"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any, Literal

from bigsmall_harness.core.safety import SafetyLimits, SimToRealStage
from bigsmall_harness.devtools.env_manager import default_repo_root, resolve_worker_launch
from bigsmall_harness.drivers.base import EmbodimentDriver
from bigsmall_harness.drivers.compat import EnvAdapterDriver
from bigsmall_harness.envs.base import EnvAdapter
from bigsmall_harness.envs.registry import BUILTIN_BENCHMARKS, create_adapter
from bigsmall_harness.protocols import SubprocessBenchmarkHost

type DriverFactory = Callable[..., EmbodimentDriver]

_BENCHMARKS = {
    "fake_arm": "fake_manipulation",
    "libero": "libero",
    "bigsmall_franka": "bigsmall_franka",
    "ros2_moveit_dry_run": "ros2_moveit_dry_run",
    "isaac_franka": "isaac_franka",
}
_ALIASES = {
    "fake_manipulation": "fake_arm",
    "mujoco_franka": "bigsmall_franka",
    "bigsmall_mujoco": "bigsmall_franka",
}


def _native_hardware_driver(
    factory: DriverFactory,
    *,
    stage: SimToRealStage | None = None,
    safety_limits: SafetyLimits | None = None,
    adapter_kwargs: dict[str, Any] | None = None,
    transport: Literal["inprocess", "subprocess"] | None = None,
    task_id: str | None = None,
    seed: int = 0,
    **options: Any,
) -> EmbodimentDriver:
    del task_id, seed
    if transport not in (None, "inprocess"):
        raise ValueError("真机驱动使用本地 SDK 接口")
    return factory(
        stage=stage, safety_limits=safety_limits, **{**(adapter_kwargs or {}), **options}
    )


def _compat_driver(
    name: str,
    *,
    stage: SimToRealStage | None = None,
    transport: Literal["inprocess", "subprocess"] | None = None,
    task_id: str | None = None,
    seed: int = 0,
    safety_limits: SafetyLimits | None = None,
    adapter_kwargs: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> EnvAdapterDriver:
    benchmark = _BENCHMARKS[name]
    entry = BUILTIN_BENCHMARKS[benchmark]
    default_transport = "subprocess" if name == "isaac_franka" else entry.default_transport
    kwargs = dict(adapter_kwargs or {})
    if name == "fake_arm":
        kwargs.setdefault("render_camera", True)
    elif name == "bigsmall_franka":
        kwargs["safety_limits"] = (safety_limits or SafetyLimits()).model_dump(mode="json")
    source: EnvAdapter | SubprocessBenchmarkHost
    if (transport or default_transport) == "subprocess":
        root = repo_root or default_repo_root()
        python, env = resolve_worker_launch(entry.runtime_profile, repo_root=root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        source = SubprocessBenchmarkHost(
            entry.factory,
            adapter_kwargs=kwargs,
            python_executable=python,
            extra_env=env,
            cwd=root,
            startup_timeout_s=90,
        )
    else:
        source = create_adapter(benchmark, **kwargs)

    effective_stage: SimToRealStage = stage or (
        "dry_run" if name == "ros2_moveit_dry_run" else "simulation"
    )
    return EnvAdapterDriver(
        source,
        driver_id=name,
        stage=effective_stage,
        task_id=task_id,
        seed=seed,
        safety_limits=safety_limits,
        dof=6 if name == "fake_arm" else 7,
        control_freq_hz=float(kwargs.get("control_freq", 20)),
    )


class DriverRegistry:
    """延迟加载已安装的第三方入口点，隔离未选中驱动的依赖。"""

    def __init__(self, *, discover: bool = True) -> None:
        from bigsmall_harness.drivers.hardware import HARDWARE_FACTORIES
        from bigsmall_harness.drivers.ros2_moveit import ROS2MoveItDriver

        self._factories: dict[str, DriverFactory] = {
            name: partial(_compat_driver, name) for name in _BENCHMARKS
        }
        self._factories["ros2_moveit"] = ROS2MoveItDriver
        self._factories.update(
            {
                name: partial(_native_hardware_driver, factory)
                for name, factory in HARDWARE_FACTORIES.items()
            }
        )
        self._plugins: dict[str, EntryPoint] = {}
        if discover:
            for plugin in entry_points(group="bigsmall_harness.drivers"):
                if (
                    plugin.dist
                    and plugin.dist.name == "bigsmall-harness"
                    and plugin.name in self._factories
                ):
                    continue
                if (
                    plugin.name in self._factories
                    or plugin.name in self._plugins
                    or plugin.name in _ALIASES
                ):
                    raise ValueError(f"驱动标识重复：{plugin.name}")
                self._plugins[plugin.name] = plugin

    def register(self, name: str, factory: DriverFactory) -> None:
        if name in self._factories or name in self._plugins or name in _ALIASES:
            raise ValueError(f"驱动标识重复：{name}")
        self._factories[name] = factory

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys() | self._plugins.keys()))

    def create(self, name: str, **kwargs: Any) -> EmbodimentDriver:
        name = _ALIASES.get(name, name)
        if name in self._factories:
            return self._factories[name](**kwargs)
        if name not in self._plugins:
            raise KeyError(f"未知驱动 {name!r}，可用驱动 {', '.join(self.names())}")
        driver = self._plugins[name].load()(**kwargs)
        if not isinstance(driver, EmbodimentDriver):
            raise TypeError(f"驱动插件 {name!r} 必须返回 EmbodimentDriver")
        return driver
