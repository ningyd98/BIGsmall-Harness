"""应用、技能与点动共用的观测和安全动作入口。"""

from __future__ import annotations

import base64
import hashlib
from collections import deque
from threading import RLock
from typing import Any
from uuid import uuid4

from bigsmall_harness.app.events import EventBus
from bigsmall_harness.app.hitl import HitlGate
from bigsmall_harness.app.mission import MissionControl
from bigsmall_harness.app.spec import AppSpec
from bigsmall_harness.core.network import NetworkSchedule
from bigsmall_harness.core.safety import HardwareUnlockToken, SafetyLimits, StagePromotionValidator
from bigsmall_harness.drivers import EmbodimentDriver, EnvAdapterDriver
from bigsmall_harness.drivers.hardware import BaseHardwareDriver
from bigsmall_harness.middleware import (
    ActionContext,
    CloudEdgeSchedulerMiddleware,
    ConsistencyGateMiddleware,
    EffectRecoveryMiddleware,
    MiddlewarePipeline,
    SafetyShieldMiddleware,
    WorldClockMiddleware,
)
from bigsmall_harness.models import ModelUnavailableError
from bigsmall_harness.perception import PerceptionPipeline, SensorBus, WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback


class ActionController:
    def __init__(
        self,
        spec: AppSpec,
        driver: EmbodimentDriver,
        limits: SafetyLimits,
        pipeline: PerceptionPipeline,
        sensors: SensorBus,
        events: EventBus,
        hitl: HitlGate,
        hardware_unlock: HardwareUnlockToken | None = None,
    ) -> None:
        self.spec = spec
        self.driver = driver
        self._perception = pipeline
        self.sensors = sensors
        self.events = events
        self._hitl = hitl
        self._hardware_unlock = hardware_unlock
        self._world_state: WorldState | None = None
        self._state_lock = RLock()
        self._frames: tuple[str, str] | None = None
        self._samples: deque[dict[str, Any]] = deque(maxlen=120)
        self._g4: dict[str, Any] = {
            "committed_steps": [],
            "completed_resubmissions": 0,
            "local_recoveries": 0,
            "steps": [],
        }
        self._network_rtt_ms = 0.0
        self._network_lost = 0
        self._cloud_calls = self._edge_calls = self._tokens = 0
        middleware = spec.middleware
        schedule = NetworkSchedule(
            schedule_id="app-network",
            rtt_ms=middleware.network_rtt_ms,
            loss_rate=middleware.network_loss_rate,
            seed=spec.driver.seed,
        )
        self.clock = WorldClockMiddleware(
            clock_domain=driver.health().clock_domain,
            network_schedule=schedule,
            pause_world_during_thinking=(
                middleware.pause_world_during_thinking
                or driver.health().clock_domain != "SIM_TIME_V1"
            ),
        )
        self.shield = SafetyShieldMiddleware(limits=limits)
        self.gate = ConsistencyGateMiddleware(
            mode=middleware.gate_mode, sensor_requirements=spec.perception.sensor_requirements
        )
        self.scheduler = CloudEdgeSchedulerMiddleware(
            mode=middleware.collaboration_mode,
            max_cloud_calls=middleware.max_cloud_calls,
            max_tokens=middleware.max_tokens,
        )
        self.reset_recovery()

    def reset_recovery(self) -> None:
        self._recovery = EffectRecoveryMiddleware(
            max_local_retries=self.spec.middleware.max_local_retries
        )
        self._chain = MiddlewarePipeline(
            (self.clock, self.shield, self.scheduler, self.gate, self._recovery)
        )
        with self._state_lock:
            self._g4 = {
                "committed_steps": [],
                "completed_resubmissions": 0,
                "local_recoveries": 0,
                "steps": [],
            }

    @property
    def world_state(self) -> WorldState | None:
        with self._state_lock:
            return self._world_state

    def record_g4(self, payload: dict[str, Any]) -> None:
        with self._state_lock:
            for name, value in payload.items():
                if name == "committed_steps" and isinstance(value, dict):
                    self._g4[name] = list(value)
                else:
                    self._g4[name] = value

    def metrics(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "world_time_s": self._world_state.timestamp_s if self._world_state else 0,
                "network_rtt_ms": self._network_rtt_ms,
                "network_lost": self._network_lost,
                "g3_rejections": self.gate.rejections,
                "g3_samples": list(self._samples),
                "g4": dict(self._g4),
                "scheduler": {
                    "cloud_calls": self._cloud_calls,
                    "edge_calls": self._edge_calls,
                    "tokens": self._tokens,
                    "max_cloud_calls": self.spec.middleware.max_cloud_calls,
                    "max_tokens": self.spec.middleware.max_tokens,
                },
                "safety_blocks": self.shield.blocks,
            }

    def observe(self, mission_id: str | None = None) -> tuple[ObservationPayload, WorldState]:
        observation = self.driver.read_observation()
        return observation, self.record_observation(observation, mission_id)

    def record_observation(self, obs: ObservationPayload, mission_id: str | None) -> WorldState:
        world = self._perception.process(obs)
        with self._state_lock:
            self.sensors.publish(obs)
            self._world_state = world
            key = (obs.observation_id, obs.context_hash)
            if key != self._frames:
                self._frames = key
                cameras = self._save_frames(obs)
                self.events.publish(
                    "observation",
                    {
                        "observation_id": obs.observation_id,
                        "sim_time_s": obs.sim_time_s,
                        "world_state": world.model_dump(mode="json"),
                        "cameras": cameras,
                    },
                    mission_id=mission_id,
                )
        return world

    def _save_frames(self, obs: ObservationPayload) -> list[dict[str, Any]]:
        cameras = []
        for camera in obs.cameras:
            if camera.rgb_png_base64 is None:
                continue
            raw = base64.b64decode(camera.rgb_png_base64, validate=True)
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                continue
            digest = hashlib.sha256(raw).hexdigest()
            relative = f"frames/{digest}.png"
            destination = self.events.session_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(raw)
            cameras.append(
                {
                    "camera_id": camera.camera_id,
                    "frame_path": relative,
                    "width": camera.width,
                    "height": camera.height,
                }
            )
        return cameras

    def dispatch(
        self,
        action: ActionPayload,
        source: ObservationPayload,
        *,
        control: MissionControl | None = None,
        requires_hitl: bool = False,
        account_hold: bool = False,
        skill_step_id: str | None = None,
    ) -> StepFeedback:
        mission_id = control.mission_id if control else None
        if control is not None:
            control.checkpoint()
        virtual_wait = account_hold and self.spec.stage == "simulation"
        if not virtual_wait and (
            requires_hitl or self.spec.stage == "supervised" or self.spec.hitl.require_all_actions
        ):
            if control is None:
                return self._blocked(source, "HITL_REQUIRED", "该动作需要任务审批")
            try:
                decision = self._hitl.request(control, action, "执行前需要人工审批")
            except TimeoutError:
                self.driver.estop("人工审批超时")
                control.estop("人工审批超时")
                self.events.publish("estop", {"active": True, "reason": "人工审批超时"})
                return self._blocked(source, "HITL_TIMEOUT", "人工审批超时，已停止动作")
            if decision.decision == "cancel_mission":
                control.cancel("操作者通过人工审批取消任务")
            if decision.decision != "approve" and decision.decision != "modify":
                return self._blocked(source, "HITL_REJECTED", "操作者拒绝执行动作")
            if decision.modified_action is not None:
                action = ActionPayload.model_validate(
                    {
                        **action.model_dump(),
                        **decision.modified_action,
                        "step_id": action.step_id,
                        "action_id": action.action_id,
                    }
                )
            wait_s = self.spec.middleware.approval_simulation_hold_s
            if (
                wait_s > 0
                and self.spec.stage == "simulation"
                and source.clock_domain == "SIM_TIME_V1"
            ):
                current = self.sensors.latest() or source
                hold = _SimulationWait(self, control, current).hold(current.episode_id, wait_s)
                if not hold.accepted:
                    return hold

        obs, world = self.observe(mission_id)
        if control is not None:
            control.checkpoint()
        trusted_action = action.model_copy(
            update={
                "source_observation_id": source.observation_id,
                "source_context_hash": source.context_hash,
            }
        )
        context = ActionContext(
            obs.episode_id,
            mission_id or "manual",
            obs,
            trusted_action,
            source_observation=source,
            geometric_error_bound_m=world.geometric_error_bound_m,
            motion_bound_m_s=world.motion_bound_m_s,
            cloud_requests_used=self._cloud_calls,
            edge_requests_used=self._edge_calls,
            tokens_used=self._tokens,
        )
        command, decisions, verdict = self._chain.run_before_action(context)
        for recorded in decisions:
            if (
                recorded.middleware == self.gate.name
                and "bound_at_completion_m" in recorded.metadata
            ):
                sample = {
                    "timestamp_s": world.timestamp_s,
                    "bound_m": recorded.metadata["bound_at_completion_m"],
                    "allowed_m": command.allowed_error_m,
                    "accepted": recorded.outcome == "ALLOW",
                    "reasons": list(recorded.reasons),
                }
                with self._state_lock:
                    self._samples.append(sample)
                self.events.publish("g3_sample", sample, mission_id=mission_id)
        if verdict.outcome != "ALLOW":
            code = verdict.reasons[0] if verdict.reasons else verdict.outcome
            event = "safety_blocked" if verdict.middleware == self.shield.name else "action_blocked"
            self.events.publish(
                event,
                {"code": code, "reasons": list(verdict.reasons), "middleware": verdict.middleware},
                mission_id=mission_id,
            )
            return self._blocked(
                obs, code, "动作被中间件拦截", recovery=verdict.middleware == self.gate.name
            )

        if control is not None:
            control.checkpoint()
        health = self.driver.health()
        if health.estop_active:
            return self._blocked(obs, "ESTOPPED", "急停锁定中")
        if health.stage != self.spec.stage or not health.connected or not health.watchdog_ok:
            return self._blocked(obs, "DRIVER_NOT_READY", "驱动状态不满足下发条件")
        if health.stage == "shadow" or (
            health.stage == "dry_run" and not isinstance(self.driver, EnvAdapterDriver)
        ):
            self.events.publish(
                "action_preview",
                {"action": command.model_dump(mode="json"), "stage": health.stage},
                mission_id=mission_id,
            )
            return StepFeedback(
                accepted=True,
                sim_time_s=obs.sim_time_s,
                observation=obs,
                details={"shadow_only": health.stage == "shadow", "sent_to_hardware": False},
            )
        if health.stage == "simulation" and not self.driver.capabilities().is_simulated:
            return self._blocked(obs, "HARDWARE_LOCKED", "仿真阶段禁止真机运动")
        if health.stage in ("supervised", "guarded_auto"):
            try:
                StagePromotionValidator.validate(
                    health.stage,
                    health.clock_domain,
                    self.shield.config.limits,
                    self._hardware_unlock,
                )
            except ValueError as exc:
                return self._blocked(obs, "HARDWARE_LOCKED", str(exc))
            if not isinstance(self.driver, BaseHardwareDriver):
                return self._blocked(obs, "HARDWARE_LOCKED", "真机驱动缺少统一安全契约")
        dispatch_event = {"action": command.model_dump(mode="json"), "sim_time_s": obs.sim_time_s}
        if skill_step_id is not None:
            dispatch_event["skill_step_id"] = skill_step_id
        self.events.publish("action_dispatch", dispatch_event, mission_id=mission_id)
        if control is not None:
            control.checkpoint()
        feedback = self.driver.send_command(command)
        if feedback.observation is not None:
            self.record_observation(feedback.observation, mission_id)
        after = self._chain.run_after_step(context, feedback)
        result = feedback.model_dump(mode="json", exclude={"observation"})
        result["middleware"] = [
            {"name": item.middleware, "outcome": item.outcome, "metadata": item.metadata}
            for item in after
        ]
        self.events.publish("action_feedback", result, mission_id=mission_id)
        return feedback

    def preview_goal(
        self,
        action: ActionPayload,
        source: ObservationPayload,
        mission_id: str,
        *,
        observed: tuple[ObservationPayload, WorldState] | None = None,
    ) -> StepFeedback | None:
        obs, world = observed or self.observe(mission_id)
        goal = action.model_copy(
            update={
                "source_observation_id": source.observation_id,
                "source_context_hash": source.context_hash,
            }
        )
        context = ActionContext(
            obs.episode_id,
            mission_id,
            obs,
            goal,
            source_observation=source,
            geometric_error_bound_m=world.geometric_error_bound_m,
            motion_bound_m_s=world.motion_bound_m_s,
        )
        for middleware in (self.clock, self.shield, self.gate):
            verdict = middleware.before_action(context)
            if verdict.outcome == "ALLOW":
                continue
            code = verdict.reasons[0] if verdict.reasons else verdict.outcome
            event = "safety_blocked" if verdict.middleware == self.shield.name else "action_blocked"
            self.events.publish(
                event,
                {
                    "code": code,
                    "reasons": list(verdict.reasons),
                    "middleware": verdict.middleware,
                    "policy_goal": True,
                },
                mission_id=mission_id,
            )
            return self._blocked(
                obs, code, "快环子目标未通过动作门禁", recovery=verdict.middleware == self.gate.name
            )
        return None

    @staticmethod
    def _blocked(
        obs: ObservationPayload, code: str, message: str, *, recovery: bool = False
    ) -> StepFeedback:
        return StepFeedback(
            accepted=False,
            error_code=code,
            message=message,
            sim_time_s=obs.sim_time_s,
            observation=obs,
            details={"recovery_allowed": recovery},
        )

    def account_model(
        self,
        control: MissionControl,
        *,
        tier: str,
        tokens: int,
        latency_ms: float,
        sent_bytes: int,
        received_bytes: int,
    ) -> None:
        source = self.sensors.latest()
        if source is None:
            raise RuntimeError("尚未收到驱动观测")
        self.record_model_usage(tier=tier, tokens=tokens, sim_time_s=source.sim_time_s)
        wait, _ = self.clock.advance_for_remote_call(
            _SimulationWait(self, control, source),
            episode_id=source.episode_id,
            sent_bytes=sent_bytes,
            received_bytes=received_bytes,
            inference_wall_s=latency_ms / 1000,
        )
        with self._state_lock:
            self._network_rtt_ms = wait.network_wait_s * 1000
            self._network_lost += int(wait.dropped)
        self.events.publish(
            "model_accounting",
            {
                "tier": tier,
                "tokens": tokens,
                "network_rtt_ms": self._network_rtt_ms,
                "dropped": wait.dropped,
                "total_hold_s": wait.total_hold_s,
            },
            mission_id=control.mission_id,
        )
        if wait.dropped:
            raise ModelUnavailableError("网络扰动丢弃了模型结果")

    def record_model_usage(self, *, tier: str, tokens: int, sim_time_s: float) -> None:
        with self._state_lock:
            self._tokens += tokens
            if tier == "cloud":
                self._cloud_calls += 1
                self.scheduler.record_cloud_call(sim_time_s)
            else:
                self._edge_calls += 1


class _SimulationWait:
    def __init__(
        self, controller: ActionController, control: MissionControl, source: ObservationPayload
    ) -> None:
        self._controller = controller
        self._control = control
        self._source = source

    def hold(self, episode_id: str, duration_s: float) -> StepFeedback:
        del episode_id
        action = ActionPayload(action_id=uuid4().hex, kind="hold", hold_duration_s=duration_s)
        return self._controller.dispatch(
            action, self._source, control=self._control, account_hold=True
        )
