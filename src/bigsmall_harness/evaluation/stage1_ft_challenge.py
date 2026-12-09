"""Repeatable MuJoCo hinge-load challenge for the Stage 1 F/T ablation only."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

from bigsmall_harness.core.safety import SafetyLimits
from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback


@dataclass(frozen=True)
class HingeBrakeProfile:
    activation_angle_deg: float
    peak_torque_nm: float
    rise_s: float
    hold_s: float
    release_s: float

    def torque_nm(self, elapsed_s: float) -> float:
        duration = self.rise_s + self.hold_s + self.release_s
        fraction = max(
            0.0, min(1.0, elapsed_s / self.rise_s, (duration - elapsed_s) / self.release_s)
        )
        return self.peak_torque_nm * fraction


# An external closing torque corresponding to about 25 N at the laptop's lip.
# The ramps avoid an instantaneous impulse. Both ablation arms use this profile.
STAGE1_HINGE_BRAKE = HingeBrakeProfile(
    activation_angle_deg=12.0,
    peak_torque_nm=6.5,
    rise_s=0.18,
    hold_s=0.14,
    release_s=0.08,
)


class _HingePulse:
    def __init__(self, runtime: SceneRuntime) -> None:
        self.runtime = runtime
        self.profile = STAGE1_HINGE_BRAKE
        self.limits = SafetyLimits()
        joint = runtime.model.joint("laptop_hinge")
        self._angle_address = int(joint.qposadr[0])
        self._dof = int(joint.dofadr[0])
        self._start_time_s: float | None = None
        self._start_angle_deg: float | None = None
        self._command_step = runtime.mj_step_count
        self._last_torque_nm = 0.0
        self._applied_steps = 0
        self._peak_torque_nm = 0.0
        self._peak_wrist_force_n = 0.0
        self._peak_wrist_torque_nm = 0.0
        self._overloaded_steps = 0

    def _measure_last_step(self) -> None:
        if self._last_torque_nm <= 0.0 or self.runtime.mj_step_count <= self._command_step:
            return
        norms = [self.runtime.wrist_norms(arm) for arm in self.runtime.arms]
        force_n = max(force for force, _ in norms)
        torque_nm = max(torque for _, torque in norms)
        self._applied_steps += 1
        self._peak_torque_nm = max(self._peak_torque_nm, self._last_torque_nm)
        self._peak_wrist_force_n = max(self._peak_wrist_force_n, force_n)
        self._peak_wrist_torque_nm = max(self._peak_wrist_torque_nm, torque_nm)
        if force_n > self.limits.max_wrist_force_n or torque_nm > self.limits.max_wrist_torque_nm:
            self._overloaded_steps += 1

    def apply(self) -> None:
        self._measure_last_step()
        self._command_step = self.runtime.mj_step_count
        time_s = float(self.runtime.data.time)
        if self._start_time_s is None:
            angle_deg = math.degrees(float(self.runtime.data.qpos[self._angle_address]))
            if angle_deg < self.profile.activation_angle_deg:
                return
            self._start_time_s = time_s
            self._start_angle_deg = angle_deg
        self._last_torque_nm = self.profile.torque_nm(time_s - self._start_time_s)
        self.runtime.data.qfrc_applied[self._dof] -= self._last_torque_nm

    def finish(self) -> None:
        self._measure_last_step()
        self.runtime.data.qfrc_applied[self._dof] += self._last_torque_nm
        self._last_torque_nm = 0.0

    def metrics(self) -> dict[str, Any]:
        return {
            "profile": asdict(self.profile),
            "activation_angle_measured_deg": self._start_angle_deg,
            "applied_steps": self._applied_steps,
            "peak_applied_torque_nm": self._peak_torque_nm,
            "peak_wrist_force_n": self._peak_wrist_force_n,
            "peak_wrist_torque_nm": self._peak_wrist_torque_nm,
            "overloaded_steps": self._overloaded_steps,
        }


class Stage1HingeBrakeAdapter(GeneralizedMujocoAdapter):
    """Apply the evaluation-only pulse during the first laptop opening attempt."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pulse: _HingePulse | None = None

    def start_episode(self, *, task_id: str, seed: int, episode_id: str) -> ObservationPayload:
        if task_id not in ("S-F1", "S-F1b"):
            raise ValueError("the Stage 1 hinge-brake challenge requires a laptop scene")
        self._pulse = None
        return super().start_episode(task_id=task_id, seed=seed, episode_id=episode_id)

    def step(self, action: ActionPayload) -> StepFeedback:
        runtime = self._runtime
        if (
            runtime is None
            or self._pulse is not None
            or action.kind != "skill"
            or action.skill_name != "HINGE_OPEN_ARC"
        ):
            return super().step(action)
        pulse = _HingePulse(runtime)
        self._pulse = pulse
        environment_step = runtime._environment_step_hook

        def combined_step() -> None:
            if environment_step is not None:
                environment_step()
            pulse.apply()

        runtime.set_environment_step_hook(combined_step)
        try:
            return super().step(action)
        finally:
            runtime.set_environment_step_hook(environment_step)
            pulse.finish()

    def evaluate_offline(self) -> OfflineEvaluation:
        evaluation = super().evaluate_offline()
        challenge = (
            self._pulse.metrics()
            if self._pulse is not None
            else {"profile": asdict(STAGE1_HINGE_BRAKE), "applied_steps": 0}
        )
        return replace(
            evaluation, native_metrics={**evaluation.native_metrics, "ft_challenge": challenge}
        )
