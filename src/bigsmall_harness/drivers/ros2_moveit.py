"""通过隔离的 ROS 2 Jazzy / MoveIt 2 运行时预览 Panda 轨迹。"""

from __future__ import annotations

from typing import Any

from bigsmall_harness.core.safety import SafetyLimits, SimToRealStage
from bigsmall_harness.drivers.base import DriverHealth, EmbodimentCapabilities
from bigsmall_harness.drivers.compat import EnvAdapterDriver
from bigsmall_harness.envs.moveit_adapter import MoveItDryRunAdapter
from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.schemas import ActionPayload, StepFeedback


class ROS2MoveItDriver(EnvAdapterDriver):
    """dry_run 仅请求规划服务，shadow 仅读取适配器观测。"""

    def __init__(
        self,
        *,
        stage: SimToRealStage = "dry_run",
        safety_limits: SafetyLimits | None = None,
        task_id: str | None = None,
        seed: int = 0,
        transport: str | None = None,
        adapter_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if stage not in ("shadow", "dry_run"):
            raise ValueError("ROS2MoveItDriver 仅支持 shadow 和 dry_run")
        if transport not in (None, "inprocess"):
            raise ValueError("ROS2MoveItDriver 仅支持 inprocess 驱动传输")
        self._moveit = MoveItDryRunAdapter(**(adapter_kwargs or {}), plan_action_goals=True)
        super().__init__(
            self._moveit,
            driver_id="ros2_moveit",
            stage=stage,
            task_id=task_id,
            seed=seed,
            safety_limits=safety_limits or SafetyLimits(),
        )

    def capabilities(self) -> EmbodimentCapabilities:
        capabilities = super().capabilities()
        manifest = self._moveit.manifest()
        return capabilities.model_copy(
            update={
                "supported_stages": ("shadow", "dry_run"),
                "supported_action_kinds": manifest.capabilities.supported_action_kinds,
                "default_safety_profile": manifest.safety_profile,
            }
        )

    def health(self) -> DriverHealth:
        health = super().health()
        return health.model_copy(
            update={"details": {**health.details, "hardware_motion_observed": False}}
        )

    def send_command(self, action: ActionPayload) -> StepFeedback:
        return self._with_no_dispatch_evidence(super().send_command(action))

    def plan_preview(self, action: ActionPayload) -> StepFeedback:
        """检查动作边界并预览目标，保持观测、逻辑时钟及评测状态。"""
        with self._lock:
            _, observation = self._require_connection()
            if self._estop.is_set():
                observation = observation.model_copy(update={"estop_engaged": True})
            decision = self._shield.before_action(
                ActionContext(observation.episode_id, self._task_id, observation, action)
            )
            error = None
            if decision.outcome != "ALLOW":
                error = decision.reasons[0] if decision.reasons else "MOVEIT_PREVIEW_BLOCKED"
            if self._estop.is_set():
                error = "EMERGENCY_STOP_ENGAGED"
            if error is None and self._stage != "dry_run":
                error = "MOVEIT_PREVIEW_REQUIRES_DRY_RUN"
            if error is not None:
                feedback = StepFeedback(
                    accepted=False,
                    error_code=error,
                    sim_time_s=observation.sim_time_s,
                    observation=observation,
                )
            else:
                feedback = self._moveit.preview_plan(action)
                if feedback.safety_violation:
                    self._record(self._moveit.observe())
            return self._with_no_dispatch_evidence(feedback)

    @staticmethod
    def _with_no_dispatch_evidence(feedback: StepFeedback) -> StepFeedback:
        if feedback.safety_violation:
            return feedback
        return feedback.model_copy(
            update={
                "details": {
                    **feedback.details,
                    "sent_to_hardware": False,
                    "direct_moveit_execute_called": False,
                    "hardware_motion_observed": False,
                }
            }
        )
