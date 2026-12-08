"""应用、技能与点动共用的观测和安全动作入口。"""

from __future__ import annotations

import base64
import hashlib
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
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
from bigsmall_harness.middleware.base import MiddlewareDecision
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
        self._operation_lock = RLock()
        self._frames: tuple[str, str] | None = None
        self._frame_seq = events.sequence
        self._cameras: list[dict[str, Any]] = []
        self._camera_history: deque[tuple[int, dict[str, str]]] = deque(maxlen=120)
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

    @contextmanager
    def simulator_operation(self) -> Iterator[None]:
        """将仿真更改与动作的最终观测、门控和下发串行化。"""
        with self._operation_lock:
            yield

    def observation_snapshot(self) -> tuple[WorldState | None, list[dict[str, Any]], int]:
        with self._state_lock:
            return self._world_state, [dict(camera) for camera in self._cameras], self._frame_seq

    def camera_frame(self, camera_id: str, seq: int | None) -> Path | None:
        with self._state_lock:
            if seq is None:
                relative = next(
                    (cam["frame_path"] for cam in self._cameras if cam["camera_id"] == camera_id),
                    None,
                )
            else:
                relative = next(
                    (
                        frames.get(camera_id)
                        for version, frames in self._camera_history
                        if version == seq
                    ),
                    None,
                )
            return self.events.session_dir / relative if relative is not None else None

    def reset_scene_observation(self, obs: ObservationPayload, seed: int) -> int:
        config = self.spec.middleware
        self.clock.configure_network(
            rtt_ms=config.network_rtt_ms,
            loss_rate=config.network_loss_rate,
            pause=config.pause_world_during_thinking,
            reset_seed=seed,
        )
        self._perception.reset_history()
        self.reset_recovery()
        with self._state_lock:
            self._frames = None
            self._network_rtt_ms = 0.0
            self._network_lost = 0
            self._samples.clear()
            self.record_observation(obs, None, phase="scene_reset")
            return self._frame_seq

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

    def observe(
        self, mission_id: str | None = None, *, phase: str = "observed"
    ) -> tuple[ObservationPayload, WorldState]:
        with self._operation_lock:
            observation = self.driver.read_observation()
            return observation, self.record_observation(observation, mission_id, phase=phase)

    def record_observation(
        self, obs: ObservationPayload, mission_id: str | None, *, phase: str = "observed"
    ) -> WorldState:
        with self._state_lock:
            world = self._perception.process(obs)
            self.sensors.publish(obs)
            self._world_state = world
            key = (obs.observation_id, obs.context_hash)
            available = {
                frame.camera_id for frame in obs.cameras if frame.rgb_png_base64 is not None
            }
            changed = (
                key != self._frames
                or phase == "sensor_changed"
                or available != {camera["camera_id"] for camera in self._cameras}
            )
            publish_frames = False
            if changed or phase != "observed":
                cameras = self._save_frames(obs) if changed else self._cameras
                if cameras or self._cameras:
                    publish_frames = True
                    self._frame_seq += 1
                    self._camera_history.append(
                        (self._frame_seq, {cam["camera_id"]: cam["frame_path"] for cam in cameras})
                    )
                self._cameras = [{**camera, "frame_seq": self._frame_seq} for camera in cameras]
            if changed:
                self._frames = key
                self.events.publish(
                    "observation",
                    {
                        "observation_id": obs.observation_id,
                        "sim_time_s": obs.sim_time_s,
                        "world_state": world.model_dump(mode="json"),
                        "cameras": self._cameras,
                    },
                    mission_id=mission_id,
                )
            if publish_frames:
                self.events.publish(
                    "camera_frame_updated",
                    {
                        "frame_seq": self._frame_seq,
                        "observation_id": obs.observation_id,
                        "cameras": self._cameras,
                        "phase": phase,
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
                    "observation_id": obs.observation_id,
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

        while True:
            if control is not None:
                control.checkpoint()
            with self._operation_lock:
                result = self._dispatch_checked(action, source, control, mission_id, skill_step_id)
            if result is not None:
                return result

    def _dispatch_checked(
        self,
        action: ActionPayload,
        source: ObservationPayload,
        control: MissionControl | None,
        mission_id: str | None,
        skill_step_id: str | None,
    ) -> StepFeedback | None:
        obs, world = self.observe(mission_id, phase="before_action")
        if control is not None and not control.checkpoint(wait=False):
            return None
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
            arm_id=trusted_action.arm,
            target_entity_id=trusted_action.target_entity_id,
        )
        command, decisions, verdict = self._chain.run_before_action(context)
        for recorded in decisions:
            self._record_g3_sample(recorded, world, command, mission_id, skill_step_id)
        if verdict.outcome != "ALLOW":
            code = verdict.reasons[0] if verdict.reasons else verdict.outcome
            event = "safety_blocked" if verdict.middleware == self.shield.name else "action_blocked"
            self.events.publish(
                event,
                {
                    "code": code,
                    "reasons": list(verdict.reasons),
                    "middleware": verdict.middleware,
                    "step_id": skill_step_id,
                },
                mission_id=mission_id,
            )
            return self._blocked(
                obs, code, "动作被中间件拦截", recovery=verdict.middleware == self.gate.name
            )

        if control is not None and not control.checkpoint(wait=False):
            return None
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
        if control is not None and not control.checkpoint(wait=False):
            return None
        self.events.publish("action_dispatch", dispatch_event, mission_id=mission_id)
        if control is not None and not control.checkpoint(wait=False):
            return None
        feedback = self.driver.send_command(command)
        if feedback.observation is not None:
            self.record_observation(feedback.observation, mission_id, phase="after_action")
        elif feedback.accepted:
            self.observe(mission_id, phase="after_action")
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
        skill_step_id: str | None = None,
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
            self._record_g3_sample(verdict, world, goal, mission_id, skill_step_id)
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
                    "step_id": skill_step_id,
                },
                mission_id=mission_id,
            )
            return self._blocked(
                obs, code, "快环子目标未通过动作门禁", recovery=verdict.middleware == self.gate.name
            )
        return None

    def _record_g3_sample(
        self,
        decision: MiddlewareDecision,
        world: WorldState,
        action: ActionPayload,
        mission_id: str | None,
        step_id: str | None,
    ) -> None:
        if (
            decision.middleware != self.gate.name
            or "bound_at_completion_m" not in decision.metadata
        ):
            return
        sample = {
            "timestamp_s": world.timestamp_s,
            "bound_m": decision.metadata["bound_at_completion_m"],
            "allowed_m": action.allowed_error_m,
            "accepted": decision.outcome == "ALLOW",
            "reasons": list(decision.reasons),
            "step_id": step_id,
            "observation_id": world.observation_id,
        }
        with self._state_lock:
            self._samples.append(sample)
        self.events.publish("g3_sample", sample, mission_id=mission_id)

    def refresh_moving_target(
        self, feedback: StepFeedback, control: MissionControl
    ) -> StepFeedback:
        """移动目标拦截后，仿真短暂保持姿态并在下一次恢复前刷新观测。"""
        source, world = feedback.observation, self.world_state
        with self._state_lock:
            retries = self._g4["local_recoveries"]
        if (
            self.spec.stage == "simulation"
            and retries < self.spec.middleware.max_local_retries
            and feedback.error_code == "completion_bound_exceeds_tolerance"
            and feedback.details.get("recovery_allowed") is True
            and source is not None
            and source.clock_domain == "SIM_TIME_V1"
            and self.driver.capabilities().is_simulated
            and world is not None
            and world.motion_bound_m_s > 0
            and not world.predicates.get("holding_object", False)
        ):
            hold = _SimulationWait(self, control, source).hold(source.episode_id, 0.4)
            if not hold.accepted or hold.safety_violation:
                return hold.model_copy(
                    update={
                        "accepted": False,
                        "details": {**hold.details, "recovery_allowed": False},
                    }
                )
        return feedback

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
