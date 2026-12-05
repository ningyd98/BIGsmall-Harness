"""Pluggable planner and edge feedback verifier interfaces (Cloud API, Local Ollama, Offline)."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from bigsmall_harness.schemas import ActionPayload, ObservationPayload


@dataclass(frozen=True)
class PlannerOutput:
    action: ActionPayload
    rationale: str = ""
    is_cloud_call: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    sent_bytes: int = 0
    received_bytes: int = 0
    wall_latency_s: float = 0.0
    provider_model: str = "offline"
    metadata: dict[str, Any] = field(default_factory=dict)


class BasePlanner(ABC):
    """Abstract planner producing the next dual-track ActionPayload from online observations."""

    @abstractmethod
    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        """Select the next action strictly from online observation and context."""


class HoldPlanner(BasePlanner):
    """Reference offline planner (like RoboRSI hold_agent) verifying comms & trace pipelines."""

    def __init__(self, *, hold_steps: int = 2, hold_duration_s: float = 0.25) -> None:
        self._hold_steps = hold_steps
        self._hold_duration_s = hold_duration_s

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        del instruction, history, icl_context
        if step_index >= self._hold_steps:
            return PlannerOutput(
                action=ActionPayload(
                    action_id=f"hold-stop-{step_index}",
                    kind="stop",
                    step_id=f"stop-{step_index}",
                    source_observation_id=observation.observation_id,
                    source_context_hash=observation.context_hash,
                ),
                rationale="hold budget reached",
                provider_model="hold-offline-v1",
            )
        return PlannerOutput(
            action=ActionPayload(
                action_id=f"hold-{step_index}",
                kind="hold",
                step_id=f"hold-{step_index}",
                hold_duration_s=self._hold_duration_s,
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
            ),
            rationale="hold posture and observe",
            provider_model="hold-offline-v1",
        )


class ScriptedPickPlacePlanner(BasePlanner):
    """Deterministic online-only pick-place planner for FakeManipulationAdapter offline tests."""

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        del instruction, history, icl_context
        xy = observation.metadata.get("estimated_target_xy", [0.40, 0.0])
        tx, ty = float(xy[0]), float(xy[1])
        holding = bool(observation.active_effects.get("holding_object", False))
        at_goal = bool(observation.active_effects.get("object_at_goal", False))

        if at_goal:
            return PlannerOutput(
                action=ActionPayload(
                    action_id=f"act-{step_index}",
                    kind="stop",
                    step_id="done",
                    source_observation_id=observation.observation_id,
                    source_context_hash=observation.context_hash,
                ),
                rationale="goal verified",
                provider_model="scripted-pick-place-v1",
            )

        if not holding:
            tcp = observation.tcp_pose
            near_target = abs(tcp[0] - tx) <= 0.02 and abs(tcp[1] - ty) <= 0.02
            if not near_target:
                return PlannerOutput(
                    action=ActionPayload(
                        action_id=f"act-{step_index}",
                        kind="eef_pose",
                        step_id="s1_approach",
                        skill_name="APPROACH",
                        target_pose=(tx, ty, 0.05),
                        expected_duration_s=0.4,
                        source_observation_id=observation.observation_id,
                        source_context_hash=observation.context_hash,
                    ),
                    rationale="approach visually estimated target",
                    is_cloud_call=(step_index == 0),
                    prompt_tokens=200 if step_index == 0 else 0,
                    completion_tokens=40 if step_index == 0 else 0,
                    sent_bytes=4096 if step_index == 0 else 0,
                    received_bytes=512 if step_index == 0 else 0,
                    wall_latency_s=0.1 if step_index == 0 else 0.0,
                    provider_model="scripted-pick-place-v1",
                )
            return PlannerOutput(
                action=ActionPayload(
                    action_id=f"act-{step_index}",
                    kind="skill",
                    step_id="s2_grasp",
                    skill_name="GRASP",
                    expected_duration_s=0.4,
                    effects=("holding_object",),
                    source_observation_id=observation.observation_id,
                    source_context_hash=observation.context_hash,
                ),
                rationale="close gripper at estimated target",
                provider_model="scripted-pick-place-v1",
            )

        return PlannerOutput(
            action=ActionPayload(
                action_id=f"act-{step_index}",
                kind="eef_pose",
                step_id="s3_place",
                skill_name="PLACE",
                target_pose=(0.40, 0.12, 0.05),
                expected_duration_s=0.4,
                irreversible=True,
                effects=("object_at_goal",),
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
            ),
            rationale="place held block at destination",
            provider_model="scripted-pick-place-v1",
        )


class OpenAICompatPlanner(BasePlanner):
    """OpenAI-compatible multimodal planner supporting cloud APIs and local Ollama endpoints."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        is_cloud: bool = True,
        timeout_s: float = 60.0,
        system_prompt: str = (
            "You are an embodied robot planner. Return strict JSON matching ActionPayload."
        ),
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._is_cloud = is_cloud
        self._timeout_s = timeout_s
        self._system_prompt = system_prompt

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        api_key = os.environ.get(self._api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "instruction": instruction,
                        "step_index": step_index,
                        "sim_time_s": observation.sim_time_s,
                        "tcp_pose": list(observation.tcp_pose),
                        "gripper_open": observation.gripper_open,
                        "active_effects": observation.active_effects,
                        "history": history,
                        "icl_context": icl_context[:4000],
                    },
                    ensure_ascii=False,
                ),
            }
        ]
        for cam in observation.cameras:
            if cam.rgb_png_base64:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{cam.rgb_png_base64}"},
                    }
                )

        body = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        body_bytes = json.dumps(body).encode("utf-8")
        t0 = time.monotonic()
        resp = httpx.post(
            f"{self._base_url}/chat/completions",
            headers=headers,
            content=body_bytes,
            timeout=self._timeout_s,
        )
        wall_s = time.monotonic() - t0
        resp.raise_for_status()
        raw_bytes = resp.content
        payload = resp.json()
        choice_text = payload["choices"][0]["message"]["content"]
        parsed = json.loads(choice_text)
        parsed.setdefault("action_id", f"llm-{step_index}")
        parsed.setdefault("source_observation_id", observation.observation_id)
        parsed.setdefault("source_context_hash", observation.context_hash)
        action = ActionPayload.model_validate(parsed)
        usage = payload.get("usage") or {}
        return PlannerOutput(
            action=action,
            rationale=str(parsed.get("rationale", "")),
            is_cloud_call=self._is_cloud,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            sent_bytes=len(body_bytes),
            received_bytes=len(raw_bytes),
            wall_latency_s=round(wall_s, 6),
            provider_model=self._model,
        )


@dataclass(frozen=True)
class FeedbackVerdict:
    satisfied: bool
    summary: str
    broken_effects: tuple[str, ...] = ()
    edge_request: bool = False


class EdgeFeedbackVerifier:
    """Lightweight edge postcondition verifier (rule-based now, local Ollama VLM ready)."""

    def verify(
        self,
        *,
        action: ActionPayload,
        observation: ObservationPayload,
    ) -> FeedbackVerdict:
        if not action.effects:
            return FeedbackVerdict(satisfied=True, summary="no declared postconditions")
        broken = tuple(
            eff for eff in action.effects if observation.active_effects.get(eff) is not True
        )
        if broken:
            return FeedbackVerdict(
                satisfied=False,
                summary=f"unverified effects: {', '.join(broken)}",
                broken_effects=broken,
                edge_request=True,
            )
        return FeedbackVerdict(
            satisfied=True,
            summary=f"verified effects: {', '.join(action.effects)}",
            edge_request=True,
        )
