"""Pluggable planner and edge feedback verifier interfaces (Cloud API, Local Ollama, Offline)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from bigsmall_harness.schemas import ActionPayload, ObservationPayload

LIBERO_SINGLE_STEP_SYSTEM_PROMPT = (
    "You are an embodied Franka robot manipulation planner in a LIBERO tabletop workspace.\n"
    "You receive two RGB images each turn:\n"
    "- Image 1 (agentview_rgb): front third-person camera looking at the table.\n"
    "  World axes in Image 1: +X = closer to camera (down/front in image), "
    "-X = farther toward robot base (up/back in image), +Y = right in image, "
    "-Y = left in image, +Z = vertically up, -Z = vertically down toward table.\n"
    "- Image 2 (eye_in_hand_rgb): wrist camera looking straight down between the fingers.\n"
    "  In Image 2: UP = +X, LEFT = +Y, RIGHT = -Y.\n"
    "Workspace calibration: tabletop is around z=0.88m, bowl rim grasp height is z=0.90-0.93m, "
    "safe lift/transport height is z=1.12-1.20m, safe workspace is x in [-0.6,0.6], "
    "y in [-0.6,0.6], z in [0.70,1.40].\n"
    "Return ONLY one valid JSON object (no markdown) with a single atomic action:\n"
    '{"kind":"directional_delta"|"eef_pose"|"skill"|"stop","step_id":"short_id",'
    '"delta_pose":[dx,dy,dz],"target_pose":[x,y,z],"skill_name":"OPEN_GRIPPER"|"CLOSE_GRIPPER"|'
    '"RETREAT","params":{"gripper":-1.0|1.0,"repeats":6},"irreversible":false,'
    '"effects":[],"rationale":"concise visual alignment and next move"}\n'
    "Rules:\n"
    "- Only populate fields required by `kind` (omit unused target_pose/delta_pose/skill_name).\n"
    "- Keep ||delta_pose|| <= 0.15m. Use gripper=-1.0 (open) while approaching, +1.0 (closed) "
    "to grasp/carry.\n"
    "- Strategy: (1) move horizontally over the target object while open, (2) descend to "
    'z~0.91m centered in wrist camera, (3) CLOSE_GRIPPER (effects=["gripper_holding_contact"]), '
    "(4) lift to z~1.15m, (5) move over the goal plate, (6) descend and OPEN_GRIPPER, "
    '(7) output kind="stop" ONLY when the object rests on the goal.'
)

LIBERO_CHUNKED_SYSTEM_PROMPT = (
    LIBERO_SINGLE_STEP_SYSTEM_PROMPT
    + '\n- Adaptive Action Chunking ENABLED: you may output kind="action_chunk" with a '
    "`chunk` list of 2 to 4 coordinated micro-steps, each item having "
    '`{"delta_pose":[dx,dy,dz],"gripper":-1.0|1.0,"repeats":4..8}` or '
    '`{"skill_name":"CLOSE_GRIPPER"|"OPEN_GRIPPER"|"RETREAT"}`, '
    "to reduce remote planning round-trips under non-pausing world clock."
)

_ALLOWED_ACTION_FIELDS: frozenset[str] = frozenset(ActionPayload.model_fields.keys())
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("empty planner response")
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object, got {type(obj).__name__}")
    return obj


def _coerce_vec3(raw: Any) -> tuple[float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    vals = [float(v) for v in raw]
    if any(not math.isfinite(v) for v in vals):
        return None
    return (vals[0], vals[1], vals[2])


def _normalize_action_dict(
    parsed: dict[str, Any],
    *,
    step_index: int,
    observation: ObservationPayload,
    allow_action_chunk: bool,
    default_ordinary_ttl_s: float,
) -> tuple[ActionPayload, str]:
    rationale = str(parsed.get("rationale", "")).strip()
    clean: dict[str, Any] = {k: v for k, v in parsed.items() if k in _ALLOWED_ACTION_FIELDS}

    kind = str(clean.get("kind") or "").strip().lower()
    if kind not in {
        "skill",
        "eef_pose",
        "directional_delta",
        "action_chunk",
        "code_as_policy",
        "hold",
        "observe",
        "stop",
    }:
        raise ValueError(f"unsupported action kind: {kind!r}")

    # Enforce single-step protocol when chunking is disabled for a baseline arm.
    if kind == "action_chunk" and not allow_action_chunk:
        raw_chunk = clean.get("chunk")
        if isinstance(raw_chunk, list) and raw_chunk and isinstance(raw_chunk[0], dict):
            first = raw_chunk[0]
            if first.get("skill_name"):
                kind = "skill"
                clean["skill_name"] = str(first["skill_name"]).upper()
            elif first.get("target_pose") is not None:
                kind = "eef_pose"
                clean["target_pose"] = first["target_pose"]
                raw_params = clean.get("params")
                merged: dict[str, Any] = dict(raw_params) if isinstance(raw_params, dict) else {}
                if "gripper" in first:
                    merged["gripper"] = float(first["gripper"])
                clean["params"] = merged
            elif first.get("delta_pose") is not None:
                kind = "directional_delta"
                clean["delta_pose"] = first["delta_pose"]
                raw_params = clean.get("params")
                merged = dict(raw_params) if isinstance(raw_params, dict) else {}
                if "gripper" in first:
                    merged["gripper"] = float(first["gripper"])
                if "repeats" in first:
                    merged["repeats"] = int(first["repeats"])
                clean["params"] = merged
            clean["chunk"] = ()
        else:
            raise ValueError("action_chunk disabled and chunk is empty")

    clean["kind"] = kind
    clean["action_id"] = f"llm-{step_index}"
    step_id = str(clean.get("step_id") or f"step-{step_index}").strip()
    clean["step_id"] = step_id or f"step-{step_index}"

    # Never allow an untrusted planner to spoof observation provenance or gate tolerances.
    clean["source_observation_id"] = observation.observation_id
    clean["source_context_hash"] = observation.context_hash
    clean["ordinary_ttl_s"] = default_ordinary_ttl_s
    clean.pop("allowed_error_m", None)

    if clean.get("delta_pose") is not None:
        vec = _coerce_vec3(clean["delta_pose"])
        if vec is None:
            clean.pop("delta_pose", None)
        else:
            clean["delta_pose"] = vec
    if clean.get("target_pose") is not None:
        vec = _coerce_vec3(clean["target_pose"])
        if vec is None:
            clean.pop("target_pose", None)
        else:
            clean["target_pose"] = vec

    if clean.get("skill_name") is not None:
        sn = str(clean["skill_name"]).strip().upper()
        clean["skill_name"] = sn or None

    if not isinstance(clean.get("params"), dict):
        clean["params"] = {}

    if "chunk" in clean and clean["chunk"] is not None:
        if isinstance(clean["chunk"], list):
            clean["chunk"] = tuple(item for item in clean["chunk"] if isinstance(item, dict))[:4]
        elif not isinstance(clean["chunk"], tuple):
            clean["chunk"] = ()
    else:
        clean["chunk"] = ()

    for tup_field in ("preconditions", "effects"):
        val = clean.get(tup_field)
        if isinstance(val, (list, tuple)):
            clean[tup_field] = tuple(str(x) for x in val if str(x).strip())
        else:
            clean[tup_field] = ()

    if kind == "directional_delta" and clean.get("delta_pose") is None:
        raise ValueError("directional_delta requires 3-element delta_pose")
    if kind == "eef_pose" and clean.get("target_pose") is None:
        raise ValueError("eef_pose requires 3-element target_pose")
    if kind == "skill" and not clean.get("skill_name"):
        raise ValueError("skill requires skill_name")
    if kind == "skill" and not clean.get("effects"):
        sn_u = str(clean.get("skill_name") or "").upper()
        if sn_u in {"CLOSE_GRIPPER", "GRASP"}:
            clean["effects"] = ("gripper_holding_contact",)
            clean["irreversible"] = True
            clean["step_id"] = "grasp_target"
        elif sn_u in {"OPEN_GRIPPER", "RELEASE"}:
            clean["effects"] = ("gripper_open",)
        elif sn_u == "RETREAT":
            clean["effects"] = ("eef_lifted",)
    if kind == "action_chunk" and not clean.get("chunk"):
        raise ValueError("action_chunk requires non-empty chunk")

    return ActionPayload.model_validate(clean), rationale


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
    """Generic OpenAI-compatible VLM planner supporting Cloud APIs and local Ollama endpoints."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        is_cloud: bool = True,
        timeout_s: float = 90.0,
        system_prompt: str | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int = 384,
        allow_action_chunk: bool = False,
        default_ordinary_ttl_s: float = 2.0,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._is_cloud = is_cloud
        self._timeout_s = timeout_s
        self._allow_action_chunk = allow_action_chunk
        self._default_ordinary_ttl_s = default_ordinary_ttl_s
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens
        if system_prompt is not None:
            self._system_prompt = system_prompt
        else:
            self._system_prompt = (
                LIBERO_CHUNKED_SYSTEM_PROMPT
                if allow_action_chunk
                else LIBERO_SINGLE_STEP_SYSTEM_PROMPT
            )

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

        user_state: dict[str, Any] = {
            "instruction": instruction,
            "step_index": step_index,
            "sim_time_s": observation.sim_time_s,
            "tcp_pose_xyz": [round(float(v), 4) for v in observation.tcp_pose[:3]],
            "gripper_open": observation.gripper_open,
            "gripper_width_m": observation.metadata.get("gripper_width_m"),
            "active_effects": observation.active_effects,
            "history": history,
        }
        if icl_context:
            user_state["icl_context"] = icl_context[:4000]

        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(user_state, ensure_ascii=False)}
        ]
        for cam in observation.cameras:
            if cam.rgb_png_base64:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{cam.rgb_png_base64}"},
                    }
                )

        body: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": self._max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort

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
        choice_msg = payload["choices"][0]["message"]
        choice_text = str(choice_msg.get("content") or "")
        usage = payload.get("usage") or {}

        meta: dict[str, Any] = {}
        try:
            parsed = _extract_json_dict(choice_text)
            action, rationale = _normalize_action_dict(
                parsed,
                step_index=step_index,
                observation=observation,
                allow_action_chunk=self._allow_action_chunk,
                default_ordinary_ttl_s=self._default_ordinary_ttl_s,
            )
        except Exception as exc:  # noqa: BLE001
            meta["parse_error"] = str(exc)
            meta["raw_output_preview"] = choice_text[:240]
            rationale = f"PARSE_ERROR: {exc}"
            action = ActionPayload(
                action_id=f"llm-fallback-{step_index}",
                kind="observe",
                step_id=f"observe-fallback-{step_index}",
                ordinary_ttl_s=self._default_ordinary_ttl_s,
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
            )

        return PlannerOutput(
            action=action,
            rationale=rationale,
            is_cloud_call=self._is_cloud,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            sent_bytes=len(body_bytes),
            received_bytes=len(raw_bytes),
            wall_latency_s=round(wall_s, 6),
            provider_model=self._model,
            metadata=meta,
        )


@dataclass(frozen=True)
class FeedbackVerdict:
    satisfied: bool
    summary: str
    broken_effects: tuple[str, ...] = ()
    edge_request: bool = False


class EdgeFeedbackVerifier:
    """Lightweight online edge postcondition & proprioceptive progress verifier."""

    def verify(
        self,
        *,
        action: ActionPayload,
        observation: ObservationPayload,
        prev_observation: ObservationPayload | None = None,
    ) -> FeedbackVerdict:
        notes: list[str] = []
        broken: list[str] = []
        satisfied = True

        if action.effects:
            missing = [
                eff for eff in action.effects if observation.active_effects.get(eff) is not True
            ]
            if missing:
                satisfied = False
                broken.extend(missing)
                notes.append(f"unverified_effects={','.join(missing)}")
            else:
                notes.append(f"verified_effects={','.join(action.effects)}")

        if prev_observation is not None:
            dx = observation.tcp_pose[0] - prev_observation.tcp_pose[0]
            dy = observation.tcp_pose[1] - prev_observation.tcp_pose[1]
            dz = observation.tcp_pose[2] - prev_observation.tcp_pose[2]
            disp = math.sqrt(dx * dx + dy * dy + dz * dz)
            notes.append(f"eef_disp={disp:.3f}m")

            is_motion = action.kind in {"directional_delta", "eef_pose", "action_chunk"}
            if is_motion and disp < 0.003:
                notes.append("motion_stalled")

            tried_close = (
                action.kind == "skill"
                and (action.skill_name or "").upper() in {"CLOSE_GRIPPER", "GRASP"}
            ) or (
                action.kind == "action_chunk"
                and any(
                    str(item.get("skill_name", "")).upper() in {"CLOSE_GRIPPER", "GRASP"}
                    or float(item.get("gripper", -1.0)) > 0.0
                    for item in action.chunk
                )
            )
            if tried_close:
                if observation.active_effects.get("gripper_holding_contact") is True:
                    notes.append("grasp_contact_confirmed")
                else:
                    satisfied = False
                    if "gripper_holding_contact" not in broken:
                        broken.append("gripper_holding_contact")
                    notes.append("grasp_empty_air_detected")

            return FeedbackVerdict(
                satisfied=satisfied,
                summary="; ".join(notes) if notes else "online edge verified",
                broken_effects=tuple(broken),
                edge_request=True,
            )

        if not action.effects:
            return FeedbackVerdict(satisfied=True, summary="no declared postconditions")
        return FeedbackVerdict(
            satisfied=satisfied,
            summary="; ".join(notes),
            broken_effects=tuple(broken),
            edge_request=True,
        )
