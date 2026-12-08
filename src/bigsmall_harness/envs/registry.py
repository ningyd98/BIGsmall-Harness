"""Central benchmark adapter registry binding each benchmark to its isolated runtime profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bigsmall_harness.envs.base import EnvAdapter
from bigsmall_harness.envs.bigsmall_franka import BigSmallFrankaAdapter
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.envs.isaac_adapter import IsaacFrankaAdapter
from bigsmall_harness.envs.libero_adapter import LiberoBenchmarkAdapter
from bigsmall_harness.envs.moveit_adapter import MoveItDryRunAdapter


@dataclass(frozen=True)
class BenchmarkEntry:
    name: str
    factory: str
    runtime_profile: str
    default_transport: str
    status: str
    description: str


BUILTIN_BENCHMARKS: dict[str, BenchmarkEntry] = {
    "fake_manipulation": BenchmarkEntry(
        name="fake_manipulation",
        factory="bigsmall_harness.envs.fake_env:FakeManipulationAdapter",
        runtime_profile="core_harness",
        default_transport="inprocess",
        status="READY",
        description="Deterministic zero-GPU manipulation test double for offline CI",
    ),
    "generalized_sim": BenchmarkEntry(
        name="generalized_sim",
        factory="bigsmall_harness.envs.generalized_mujoco.adapter:GeneralizedMujocoAdapter",
        runtime_profile="generalized_mujoco",
        default_transport="subprocess",
        status="READY",
        description="v1.3 Core 9 generalized MuJoCo suite (single/dual Franka, RGB-D, OOD)",
    ),
    "libero": BenchmarkEntry(
        name="libero",
        factory="bigsmall_harness.envs.libero_adapter:LiberoBenchmarkAdapter",
        runtime_profile="libero",
        default_transport="subprocess",
        status="READY",
        description="LIBERO / LIBERO-PRO / LIBERO-Long++ multi-step benchmark (SIM_TIME_V1 + hold)",
    ),
    "bigsmall_franka": BenchmarkEntry(
        name="bigsmall_franka",
        factory="bigsmall_harness.envs.bigsmall_franka:BigSmallFrankaAdapter",
        runtime_profile="bigsmall_mujoco",
        default_transport="subprocess",
        status="READY",
        description="Sibling BIGsmall Franka Panda MuJoCo EGL RGB-D tabletop benchmark",
    ),
    "ros2_moveit_dry_run": BenchmarkEntry(
        name="ros2_moveit_dry_run",
        factory="bigsmall_harness.envs.moveit_adapter:MoveItDryRunAdapter",
        runtime_profile="ros2_moveit",
        default_transport="inprocess",
        status="READY",
        description="ROS 2 Jazzy + MoveIt 2 planning-only dry-run adapter (no hardware execute)",
    ),
    "isaac_franka": BenchmarkEntry(
        name="isaac_franka",
        factory="bigsmall_harness.envs.isaac_adapter:IsaacFrankaAdapter",
        runtime_profile="isaac_sim",
        default_transport="inprocess",
        status="READY",
        description="NVIDIA Isaac Sim 6.0 headless Franka adapter with 16 GB VRAM guard",
    ),
}


def list_benchmarks() -> tuple[BenchmarkEntry, ...]:
    return tuple(BUILTIN_BENCHMARKS.values())


def create_adapter(name: str, **kwargs: Any) -> EnvAdapter:
    if name == "fake_manipulation":
        return FakeManipulationAdapter(**kwargs)
    if name == "generalized_sim":
        from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

        return GeneralizedMujocoAdapter(**kwargs)
    if name == "libero":
        return LiberoBenchmarkAdapter(**kwargs)
    if name == "bigsmall_franka":
        return BigSmallFrankaAdapter(**kwargs)
    if name == "ros2_moveit_dry_run":
        return MoveItDryRunAdapter(**kwargs)
    if name == "isaac_franka":
        return IsaacFrankaAdapter(**kwargs)
    from bigsmall_harness.drivers import DriverBenchmarkAdapter, DriverRegistry

    drivers = DriverRegistry()
    if name in drivers.names():
        return DriverBenchmarkAdapter(drivers.create(name, **kwargs))
    available = ", ".join(sorted(BUILTIN_BENCHMARKS))
    raise KeyError(f"unknown benchmark {name!r}; expected one of: {available}")
