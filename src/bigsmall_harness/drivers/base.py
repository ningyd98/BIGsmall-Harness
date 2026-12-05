"""具身本体的硬件抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from bigsmall_harness.core.clock import ClockDomain
from bigsmall_harness.core.safety import SimToRealStage
from bigsmall_harness.schemas.models import (
    ActionKind,
    ActionPayload,
    ObservationPayload,
    StepFeedback,
)


class EmbodimentCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    driver_id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    embodiment_type: str = "arm_7dof"
    dof: int = Field(default=7, gt=0)
    control_freq_hz: float = Field(default=20, gt=0, allow_inf_nan=False)
    camera_ids: tuple[str, ...] = ()
    supported_action_kinds: tuple[ActionKind, ...] = ()
    is_simulated: bool = True
    supported_stages: tuple[SimToRealStage, ...] = ("simulation",)
    default_safety_profile: str = "default"


class DriverHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    connected: bool
    stage: SimToRealStage
    clock_domain: ClockDomain
    estop_active: bool = False
    watchdog_ok: bool = False
    last_heartbeat_s: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class EmbodimentDriver(ABC):
    @abstractmethod
    def capabilities(self) -> EmbodimentCapabilities:
        """声明驱动能力。"""

    @abstractmethod
    def health(self) -> DriverHealth:
        """读取当前安全与连接状态。"""

    @abstractmethod
    def connect(self) -> None:
        """打开运行时和在线观测通道。"""

    @abstractmethod
    def disconnect(self) -> None:
        """释放驱动资源。"""

    @abstractmethod
    def read_observation(self) -> ObservationPayload:
        """读取最新可在线获取的观测，不推进仿真。"""

    @abstractmethod
    def send_command(self, action: ActionPayload) -> StepFeedback:
        """通过确定性护栏后下发指令。"""

    @abstractmethod
    def hold(self, duration_s: float) -> StepFeedback:
        """保持姿态，仿真时显式推进物理时钟。"""

    @abstractmethod
    def estop(self, reason: str) -> None:
        """立即锁定动作入口。"""

    @abstractmethod
    def reset_estop(self, operator_id: str) -> None:
        """由具名操作者解除本次急停。"""

    @abstractmethod
    def query(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """运行只读查询。"""

    def start_benchmark_episode(
        self, *, task_id: str, seed: int, episode_id: str
    ) -> ObservationPayload:
        """有确定性任务重置的仿真插件可覆盖此评测入口。"""
        if task_id != "default" or seed != 0 or not self.capabilities().is_simulated:
            raise ValueError("驱动未声明此任务或种子的仿真重置能力")
        if self.health().connected:
            self.disconnect()
        self.connect()
        return self.read_observation().model_copy(update={"episode_id": episode_id})
