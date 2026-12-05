"""Online policy contracts and lazy third-party registration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from bigsmall_harness.perception import WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload


class PolicyCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    nominal_hz: float = Field(default=20.0, ge=10.0, le=50.0)
    image_input: bool = False
    chunk_output: bool = False
    predict_timeout_s: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)


class PolicyGoal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subgoal: str = Field(min_length=1)
    target_object: str | None = None
    target_pose: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None


class PolicyRequest(BaseModel):
    """Expose camera frames, typed proprioception and online scene estimates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation: ObservationPayload
    world_state: WorldState
    task_text: str = Field(min_length=1)
    goal: PolicyGoal | None = None

    @model_validator(mode="after")
    def sanitize_online_input(self) -> Self:
        obs = self.observation
        world = self.world_state
        if world.observation_id != obs.observation_id or world.clock_domain != obs.clock_domain:
            raise ValueError("WorldState 与 ObservationPayload 必须来自同一帧和时钟域")
        object.__setattr__(self, "observation", obs.model_copy(deep=True, update={"metadata": {}}))
        object.__setattr__(
            self,
            "world_state",
            world.model_copy(
                deep=True,
                update={"proprio": {"tcp_pose": obs.tcp_pose, "gripper_open": obs.gripper_open}},
            ),
        )
        return self


class PolicyStepOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionPayload | None = None
    action_chunk: tuple[ActionPayload, ...] = Field(default=(), max_length=256)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    inference_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    source_observation: ObservationPayload | None = None
    complete_after_action: bool = False
    done: bool = False
    error_code: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if (
            sum(
                (self.action is not None, bool(self.action_chunk), self.done, bool(self.error_code))
            )
            != 1
        ):
            raise ValueError("策略需返回单步、动作块、完成状态或错误状态之一")
        if self.complete_after_action and self.action is None:
            raise ValueError("完成标记必须对应一个动作")
        return self


class FastPolicy(ABC):
    """Predict one action or a finite chunk without operating the robot."""

    capabilities = PolicyCapabilities()

    @abstractmethod
    def predict(self, request: PolicyRequest) -> PolicyStepOutput: ...

    def reset(self) -> None:
        """Discard cached actions after replanning or stopping."""
        return None

    def health(self) -> bool:
        return True

    def close(self) -> None:
        """Release the policy's resources."""
        return None


class PolicyRegistry:
    """Discover installed policies without importing unselected plugins."""

    def __init__(self, *, discover: bool = True) -> None:
        from bigsmall_harness.policies.controllers import MoveItMotionPolicy, VisualServoPolicy
        from bigsmall_harness.policies.vla_http import VLAHttpPolicyClient

        self._factories: dict[str, Callable[..., FastPolicy]] = {
            "vla_http": VLAHttpPolicyClient,
            "visual_servo": VisualServoPolicy,
            "moveit_motion": MoveItMotionPolicy,
        }
        self._plugins: dict[str, EntryPoint] = {}
        if discover:
            for plugin in entry_points(group="bigsmall_harness.policies"):
                if (
                    plugin.dist
                    and plugin.dist.name == "bigsmall-harness"
                    and plugin.name in self._factories
                ):
                    continue
                self._check_name(plugin.name)
                self._plugins[plugin.name] = plugin

    def _check_name(self, name: str) -> None:
        if name in self._factories or name in self._plugins:
            raise ValueError(f"策略标识重复：{name}")

    def register(self, name: str, factory: Callable[..., FastPolicy]) -> None:
        self._check_name(name)
        self._factories[name] = factory

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys() | self._plugins.keys()))

    def create(self, name: str, **kwargs: Any) -> FastPolicy:
        if name in self._factories:
            policy = self._factories[name](**kwargs)
        elif name in self._plugins:
            policy = self._plugins[name].load()(**kwargs)
        else:
            raise KeyError(f"未知策略 {name!r}，可用策略：{', '.join(self.names())}")
        if not isinstance(policy, FastPolicy):
            raise TypeError(f"策略插件 {name!r} 必须返回 FastPolicy")
        return policy
