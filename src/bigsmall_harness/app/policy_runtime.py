"""把快环策略接入应用的统一感知、审批和动作护栏。"""

from __future__ import annotations

import json
from threading import RLock
from typing import Any

from pydantic import TypeAdapter, ValidationError

from bigsmall_harness.app.control import ActionController
from bigsmall_harness.app.mission import MissionControl
from bigsmall_harness.app.spec import PolicyDefinition
from bigsmall_harness.drivers import EmbodimentDriver
from bigsmall_harness.drivers.ros2_moveit import ROS2MoveItDriver
from bigsmall_harness.models import ModelGateway, ModelUnavailableError
from bigsmall_harness.perception import WorldState
from bigsmall_harness.policies import DualRateController, FastPolicy, PolicyGoal, PolicyRegistry
from bigsmall_harness.policies.base import PolicyRequest
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback

_GOAL = TypeAdapter(PolicyGoal | None)


class PolicyRuntime:
    def __init__(self, definitions: tuple[PolicyDefinition, ...], driver: EmbodimentDriver) -> None:
        self._definitions = {definition.key: definition for definition in definitions}
        if len(self._definitions) != len(definitions):
            raise ValueError("应用内的快环策略标识必须唯一")
        self._driver = driver
        self._registry = PolicyRegistry()
        self._policies: dict[str, FastPolicy] = {}
        self._controllers: dict[str, DualRateController] = {}
        self._lock = RLock()

    def policy(self, key: str) -> FastPolicy:
        with self._lock:
            if key not in self._policies:
                definition = self._definitions[key]
                options = dict(definition.options)
                if definition.name == "moveit_motion" and isinstance(
                    self._driver, ROS2MoveItDriver
                ):
                    options.setdefault("plan_preview", self._driver.plan_preview)
                self._policies[key] = self._registry.create(definition.name, **options)
            return self._policies[key]

    def default_handle(self) -> FastPolicy | None:
        key = next(iter(self._definitions), None)
        return self.policy(key) if key is not None else None

    def status(self) -> list[dict[str, Any]]:
        with self._lock:
            output = []
            for key, definition in self._definitions.items():
                controller = self._controllers.get(key)
                metrics = (
                    controller.metrics().model_dump(mode="json") if controller is not None else None
                )
                output.append(
                    {
                        "policy_id": key,
                        "name": definition.name,
                        "fast_hz": definition.fast_hz,
                        "slow_hz": definition.slow_hz,
                        "connected": metrics["policy_connected"] if metrics else None,
                        "metrics": metrics,
                    }
                )
            return output

    def close(self) -> None:
        with self._lock:
            for policy in self._policies.values():
                policy.close()
            self._policies.clear()
            self._controllers.clear()

    def run(
        self,
        key: str,
        action: ActionPayload,
        source: ObservationPayload,
        *,
        instruction: str,
        motion: ActionController,
        control: MissionControl,
        requires_hitl: bool,
        models: ModelGateway,
    ) -> StepFeedback:
        control.checkpoint()
        skill_step_id = action.step_id.rsplit(":", 1)[0]
        blocked = motion.preview_goal(
            action, source, control.mission_id, skill_step_id=skill_step_id
        )
        if blocked is not None:
            return blocked
        definition = self._definitions[key]
        with self._lock:
            controller = self._controllers.get(key)
            if controller is None:
                controller = DualRateController(
                    self.policy(key), fast_hz=definition.fast_hz, slow_hz=definition.slow_hz
                )
                self._controllers[key] = controller
        goal = PolicyGoal(
            subgoal=str(action.params.get("subgoal") or action.skill_name or instruction),
            target_object=action.target_object,
            target_pose=action.target_pose,
        )
        provenance = {goal: source}
        approved_goal = goal

        def observe() -> tuple[ObservationPayload, WorldState]:
            control.checkpoint()
            return motion.observe(control.mission_id)

        def dispatch(proposal: ActionPayload, observation: ObservationPayload) -> StepFeedback:
            now, world = observe()
            denied = authorize(approved_goal, now, world)
            if denied is not None:
                return denied
            return motion.dispatch(
                proposal,
                observation,
                control=control,
                requires_hitl=requires_hitl,
                skill_step_id=skill_step_id,
            )

        def stopped() -> bool:
            return control.cancelled.is_set() or self._driver.health().estop_active

        def authorize(
            selected: PolicyGoal, observation: ObservationPayload, world: WorldState
        ) -> StepFeedback | None:
            nonlocal approved_goal
            approved_goal = selected
            target = action.model_copy(
                update={
                    "target_pose": selected.target_pose,
                    "target_object": selected.target_object,
                }
            )
            return motion.preview_goal(
                target,
                provenance[selected],
                control.mission_id,
                observed=(observation, world),
                skill_step_id=skill_step_id,
            )

        def replan(request: PolicyRequest, reason: str) -> PolicyGoal | None:
            motion.events.publish(
                "policy_replan", {"policy_id": key, "reason": reason}, mission_id=control.mission_id
            )
            if stopped():
                return None
            updated = self._replan_goal(request, goal, reason, motion, control, models)
            if updated is None and not stopped():
                raise RuntimeError("慢环未找到满足护栏的可观测子目标")
            if updated is not None:
                provenance[updated] = request.observation
            return updated

        result = controller.run(
            instruction,
            observe=observe,
            dispatch=dispatch,
            should_stop=stopped,
            slow_plan=replan,
            max_steps=definition.max_steps,
            initial_goal=goal,
            authorize_goal=authorize,
        )
        metrics = result.metrics.model_dump(mode="json")
        motion.events.publish(
            "policy_metrics",
            {"policy_id": key, "reason": result.reason, **metrics},
            mission_id=control.mission_id,
        )
        control.checkpoint()
        if result.reason == "completed":
            latest = motion.sensors.latest() or source
            return result.feedback or StepFeedback(
                accepted=True, sim_time_s=latest.sim_time_s, observation=latest
            )
        if result.feedback is not None and not result.feedback.accepted:
            return result.feedback.model_copy(
                update={"details": {**result.feedback.details, "recovery_allowed": False}}
            )
        latest = motion.sensors.latest() or source
        return StepFeedback(
            accepted=False,
            error_code=f"POLICY_{result.reason.upper()}",
            message="快环策略未完成子目标",
            sim_time_s=latest.sim_time_s,
            observation=latest,
            details={"recovery_allowed": False, **metrics},
        )

    def _replan_goal(
        self,
        request: PolicyRequest,
        fallback: PolicyGoal,
        reason: str,
        motion: ActionController,
        control: MissionControl,
        models: ModelGateway,
    ) -> PolicyGoal | None:
        budget = motion.metrics()["scheduler"]
        if models.status()["current_tier"] != "offline" and budget["tokens"] < budget["max_tokens"]:
            complete = (
                models.complete
                if budget["cloud_calls"] < budget["max_cloud_calls"]
                else models.complete_edge
            )
            details = {
                "task": request.task_text,
                "reason": reason,
                "goal": fallback.model_dump(mode="json"),
                "world": request.world_state.model_dump(mode="json"),
            }
            content: list[dict[str, Any]] = [
                {"type": "text", "text": json.dumps(details, ensure_ascii=False)}
            ]
            for camera in request.observation.cameras:
                if camera.rgb_png_base64:
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{camera.rgb_png_base64}"},
                        }
                    )
                    break
            try:
                response = complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "依据在线观测调整子目标。只返回 subgoal、target_object、"
                                "target_pose 组成的 JSON，或 null。"
                            ),
                        },
                        {"role": "user", "content": content},
                    ]
                )
                motion.record_model_usage(
                    tier=response.tier,
                    tokens=response.tokens,
                    sim_time_s=request.observation.sim_time_s,
                )
                candidate = _GOAL.validate_json(response.text)
                if candidate is None or control.cancelled.is_set():
                    return None
                preview = ActionPayload(
                    action_id="policy-replan", kind="skill", target_pose=candidate.target_pose
                )
                if (
                    motion.preview_goal(
                        preview,
                        request.observation,
                        control.mission_id,
                        observed=(request.observation, request.world_state),
                    )
                    is None
                ):
                    return candidate
                return None
            except (ModelUnavailableError, ValidationError):
                motion.events.publish(
                    "policy_replan_degraded", {"reason": reason}, mission_id=control.mission_id
                )
        if fallback.target_object is not None and fallback.target_pose is None:
            observed = request.world_state.entities.get(fallback.target_object)
            if observed is None or observed.position_m is None:
                return None
            return fallback.model_copy(update={"target_pose": observed.position_m})
        return fallback
