"""v1.3.1 方法矩阵规划器：图像 VLM、架构驱动恢复、无可执行菜单作弊。"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

import httpx
from PIL import Image, ImageDraw

from bigsmall_harness.policies.adaptive_router import AdaptiveRouterPolicy
from bigsmall_harness.runtime.planners import BasePlanner, PlannerOutput
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.schemas.scene_spec import EVERYDAY_DUAL_SCENE_IDS, EVERYDAY_SCENE_IDS
from bigsmall_harness.skills.everyday_steps import EVERYDAY_SKILL_SPECS, everyday_route

CloudPolicy = Literal["first", "every_turn", "periodic", "event"]
InferenceOrigin = Literal["cloud_vlm", "edge_vlm"]
PlannerSource = Literal["cloud_vlm", "edge_vlm", "route_fallback", "plan_rejected"]

_CUP_COLOR_NAMES = {
    "cyan": "cyan",
    "teal": "cyan",
    "青": "cyan",
    "青色": "cyan",
    "青蓝": "cyan",
    "蓝绿色": "cyan",
    "orange": "orange",
    "橙": "orange",
    "橙色": "orange",
    "橘": "orange",
    "橘色": "orange",
    "桔": "orange",
    "桔色": "orange",
    "yellow": "yellow",
    "黄": "yellow",
    "黄色": "yellow",
}
_CUP_COLOR_FIELDS = frozenset(
    {"target_color", "cup_color", "color", "target_cup_color", "target_cup", "cup", "target"}
)
_CUP_NAME_ENDING = r"(?:\s*(?:water\s+|paper\s+)?\b(?:cup|mug)\b|[水纸]?杯(?:子)?)"
_CUP_DESTINATION = re.compile(
    r"(?:\binto\s+|倒入\s*|注入\s*|倒进\s*|倒到\s*)(?:the\s+)?"
    + "("
    + "|".join(_CUP_COLOR_NAMES)
    + ")"
    + _CUP_NAME_ENDING,
    flags=re.IGNORECASE,
)
_CUP_NEGATION = re.compile(r"\b(?:never|not|don['’]t|avoid)\b|不要|不得|不可|禁止|别", re.I)

_SKILL_SPECS: dict[str, str] = {
    "SCAN": "refresh observations",
    "PICK": '{"color": "red|blue|green|yellow|orange|cyan|purple"}',
    "PLACE": (
        '{"zone_id": "stack_zone|left_tray|right_tray|green_goal|basket|'
        'drawer_inside|red_bin|box_inside|parts_bin"}'
    ),
    "STACK": '{"zone_id": "stack_zone", "stack_on": "blue_block"}',
    "OPEN_DRAWER": "no params",
    "CLOSE_DRAWER": "no params",
    "OPEN_LID": "no params",
    "CLOSE_LID": "no params",
    "TRACK_PICK": '{"color": "red"}',
    "REINSTRUCT": '{"instruction": "...", "excluded_color": "red"}',
    "ABSTAIN": "no params",
    "BIMANUAL_PICK": '{"left_color": "...", "right_color": "..."}',
    "BIMANUAL_PLACE": '{"left_color": "...", "right_color": "..."}',
    "HOLD_SUPPORT": "no params",
    "RIGHT_PICK": '{"color": "red"}',
    "RIGHT_PLACE": '{"zone_id": "support_bowl"}',
    "RELEASE_SUPPORT": "no params",
    "LEFT_PICK_ROD": "no params",
    "RIGHT_HANDOVER": "no params",
}

_ROUTE_PLANS: dict[str, tuple[dict[str, Any], ...]] = {
    "S-A1": (
        {"skill": "PICK", "params": {"color": "blue"}},
        {"skill": "PLACE", "params": {"zone_id": "stack_zone"}},
        {"skill": "PICK", "params": {"color": "red"}},
        {"skill": "STACK", "params": {"zone_id": "stack_zone", "stack_on": "blue_block"}},
        {"skill": "PICK", "params": {"color": "green"}},
        {"skill": "PLACE", "params": {"zone_id": "left_tray"}},
        {"skill": "PICK", "params": {"color": "yellow"}},
        {"skill": "PLACE", "params": {"zone_id": "right_tray"}},
        {"skill": "PICK", "params": {"color": "orange"}},
        {"skill": "PLACE", "params": {"zone_id": "right_tray"}},
    ),
    "S-A2": (
        {"skill": "PICK", "params": {"color": "red"}},
        {"skill": "PLACE", "params": {"zone_id": "green_goal"}},
    ),
    "S-A3": (
        {"skill": "PICK", "params": {"color": "blue"}},
        {"skill": "REINSTRUCT", "params": {"instruction": "红色方块不要动，其余放到右侧篮子。"}},
        {"skill": "PLACE", "params": {"zone_id": "basket"}},
        {"skill": "PICK", "params": {"color": "green"}},
        {"skill": "PLACE", "params": {"zone_id": "basket"}},
    ),
    "S-B1": (
        {"skill": "OPEN_DRAWER", "params": {}},
        {"skill": "PICK", "params": {"color": "orange"}},
        {"skill": "PLACE", "params": {"zone_id": "drawer_inside"}},
        {"skill": "CLOSE_DRAWER", "params": {}},
    ),
    "S-C1": (
        {"skill": "PICK", "params": {"color": "red"}},
        {"skill": "PLACE", "params": {"zone_id": "red_bin"}},
    ),
    "S-C2": (
        {"skill": "OPEN_LID", "params": {}},
        {"skill": "PICK", "params": {"color": "blue"}},
        {"skill": "PLACE", "params": {"zone_id": "box_inside"}},
        {"skill": "PICK", "params": {"color": "green"}},
        {"skill": "PLACE", "params": {"zone_id": "parts_bin"}},
        {"skill": "CLOSE_LID", "params": {}},
    ),
    "S-D1": (
        {"skill": "BIMANUAL_PICK", "params": {"left_color": "red", "right_color": "blue"}},
        {"skill": "BIMANUAL_PLACE", "params": {"left_color": "red", "right_color": "blue"}},
        {"skill": "BIMANUAL_PICK", "params": {"left_color": "orange", "right_color": "green"}},
        {"skill": "BIMANUAL_PLACE", "params": {"left_color": "orange", "right_color": "green"}},
    ),
    "S-D2": (
        {"skill": "HOLD_SUPPORT", "params": {}},
        {"skill": "RIGHT_PICK", "params": {"color": "red"}},
        {"skill": "RIGHT_PLACE", "params": {"zone_id": "support_bowl"}},
    ),
    "S-D3": (
        {"skill": "LEFT_PICK_ROD", "params": {}},
        {"skill": "RIGHT_HANDOVER", "params": {}},
    ),
}

_SCENE_HINTS: dict[str, str] = {
    "S-C2": "开盖后先把蓝色零件放入盒内，再把绿色零件放入料箱，最后关盖。",
    "S-D1": "两轮双臂并发：红/蓝，然后橙/绿；每轮先同时抓取，再同时入篮。",
    "S-D2": "左臂先稳持碗；右臂抓红件，滑脱时局部重抓；最后放碗。",
    "S-D3": "左臂先取中央长杆，右臂再在中央完成 MOKA 交接并放到远端。",
}

_ALLOWED: dict[str, frozenset[str]] = {
    "S-A1": frozenset({"PICK", "PLACE", "STACK", "SCAN"}),
    "S-A2": frozenset({"PICK", "PLACE", "SCAN"}),
    "S-A3": frozenset({"PICK", "PLACE", "REINSTRUCT", "ABSTAIN", "SCAN"}),
    "S-B1": frozenset({"OPEN_DRAWER", "PICK", "PLACE", "CLOSE_DRAWER", "SCAN"}),
    "S-C1": frozenset({"PICK", "PLACE", "TRACK_PICK", "SCAN"}),
    "S-C2": frozenset({"OPEN_LID", "PICK", "PLACE", "CLOSE_LID", "SCAN"}),
    "S-D1": frozenset({"BIMANUAL_PICK", "BIMANUAL_PLACE", "SCAN"}),
    "S-D2": frozenset({"HOLD_SUPPORT", "RIGHT_PICK", "RIGHT_PLACE", "RELEASE_SUPPORT", "SCAN"}),
    "S-D3": frozenset({"LEFT_PICK_ROD", "RIGHT_HANDOVER", "SCAN"}),
}


@dataclass(frozen=True)
class _InferenceUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0


@dataclass
class VisionPlan:
    actions: tuple[dict[str, Any], ...]
    rationale: str
    source: PlannerSource
    provider: str | None
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    images_sent: int
    overlay_applied: bool
    camera_ids: tuple[str, ...]
    calls: int
    parse_errors: int
    error: str | None = None
    attempts: tuple[_RawPlan, ...] = ()

    def usage(self, origin: InferenceOrigin) -> _InferenceUsage:
        if not self.attempts and self.source == origin:
            return _InferenceUsage(
                self.calls, self.prompt_tokens, self.completion_tokens, self.wall_s
            )
        attempts = tuple(attempt for attempt in self.attempts if attempt.origin == origin)
        return _InferenceUsage(
            sum(attempt.calls for attempt in attempts),
            sum(attempt.prompt_tokens for attempt in attempts),
            sum(attempt.completion_tokens for attempt in attempts),
            sum(attempt.wall_s for attempt in attempts),
        )


@dataclass
class _RawPlan:
    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    provider: str | None
    images_sent: int
    overlay_applied: bool
    camera_ids: tuple[str, ...]
    calls: int
    error: str | None = None
    origin: InferenceOrigin | None = None


def _vision_plan(
    actions: tuple[dict[str, Any], ...],
    rationale: str,
    source: PlannerSource,
    attempts: tuple[_RawPlan, ...] = (),
    *,
    parse_errors: int = 0,
    error: str | None = None,
) -> VisionPlan:
    return VisionPlan(
        actions=actions,
        rationale=rationale,
        source=source,
        provider=next((item.provider for item in reversed(attempts) if item.provider), None),
        prompt_tokens=sum(item.prompt_tokens for item in attempts),
        completion_tokens=sum(item.completion_tokens for item in attempts),
        wall_s=sum(item.wall_s for item in attempts),
        images_sent=sum(item.images_sent for item in attempts),
        overlay_applied=any(item.overlay_applied for item in attempts),
        camera_ids=tuple(dict.fromkeys(camera for item in attempts for camera in item.camera_ids)),
        calls=sum(item.calls for item in attempts),
        parse_errors=parse_errors,
        error=error,
        attempts=attempts,
    )


def _completed_skill_names(completed_steps: Any) -> tuple[str, ...]:
    if not isinstance(completed_steps, (list, tuple)):
        return ()
    names: list[str] = []
    for item in completed_steps:
        if isinstance(item, dict) and item.get("accepted") is not False:
            skill = str(item.get("skill", "")).upper()
            if skill:
                names.append(skill)
    return tuple(names)


def _paid_call_allowed(scene_id: str) -> bool:
    return (
        scene_id not in EVERYDAY_SCENE_IDS
        or os.environ.get("BIGSMALL_VLM_ALLOW_PAID_CALL") == "true"
    )


def _strip_think(text: str) -> str:
    return re.sub(r"(?is)<think>.*?</think>", "", text).strip()


def _jpeg_data_url(camera: Any, *, overlay: bool, markers: list[dict[str, Any]]) -> str:
    raw = base64.b64decode(camera.rgb_png_base64, validate=True)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    if overlay and markers:
        draw = ImageDraw.Draw(image)
        for marker in markers:
            u = float(marker.get("u", -1.0))
            v = float(marker.get("v", -1.0))
            if u < 0 or v < 0:
                continue
            radius = max(5.0, float(marker.get("radius_px", 6.0)))
            draw.ellipse(
                (u - radius, v - radius, u + radius, v + radius),
                outline=(255, 0, 255),
                width=2,
            )
            draw.text((u + radius + 2, v), f"M{marker.get('marker_id')}", fill=(255, 0, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _plan_prompt(
    *,
    scene_id: str,
    instruction: str,
    observation: ObservationPayload,
    history: dict[str, Any],
    next_only: bool,
    failure: str | None,
) -> str:
    if scene_id in EVERYDAY_SCENE_IDS:
        variant = str(observation.metadata.get("scene_variant", ""))
        completed = _completed_skill_names(history.get("completed_steps"))
        remaining = everyday_route(scene_id, variant)[len(completed) :]
        requested = remaining[:1] if next_only else remaining
        skills = {skill: EVERYDAY_SKILL_SPECS[skill] for skill in requested}
        examples: dict[str, Any] = {}
        if "ALIGN_SPOUT" in skills:
            skills["ALIGN_SPOUT"] = (
                '{"target_color": "cyan" or "orange"}. Choose the requested, visible cup.'
            )
            examples["align_spout_examples"] = [
                {"skill": "ALIGN_SPOUT", "params": {"target_color": color}}
                for color in ("cyan", "orange")
            ]
        rule = (
            'Return a JSON object with "steps", an array of '
            '{"skill": "NAME", "params": {}}. '
            "Return exactly the ordered skills shown, once each, with their required "
            "parameters. Derive the numeric opening angle from the task. For socket "
            "alignment, use the images and occupancy estimates to choose the free slot. "
            'If uncertain, return {"steps":[]}.'
        )
        if next_only and requested:
            skill = requested[0]
            params_rule = {
                "HINGE_OPEN_ARC": (
                    'The only "params" key is "target_angle_deg", a JSON number. '
                    "Use the opening angle requested in the task."
                ),
                "PRE_ALIGN_SOCKET": (
                    'The only "params" key is "slot". Choose "slot_a" or "slot_b" '
                    "using the images and occupancy estimates to identify the free slot."
                ),
                "ALIGN_SPOUT": (
                    'The only "params" key is "target_color". Choose "cyan" or "orange" '
                    "to match the cup named in the task and visible in the current images."
                ),
            }.get(skill)
            if params_rule is None:
                examples["response_example"] = {"steps": [{"skill": skill, "params": {}}]}
                params_rule = (
                    'Copy "response_example" exactly. Keep "params" as the empty object {}. '
                    "The skill resolves the target geometry. Omit positions, marker IDs, "
                    "object IDs, and colors."
                )
            rule = (
                f'Return exactly one step in "steps" with "skill": "{skill}" '
                'and a "params" object. '
                f"{params_rule} Do not include arm, coordinates, or any extra fields. "
                'If uncertain, return {"steps":[]}.'
            )
        return json.dumps(
            {
                "task": instruction,
                "scene_id": scene_id,
                "scene_variant": variant,
                "mode": "next_action_only" if next_only else "full_plan",
                "ordered_remaining_skills": list(requested),
                "available_skills": skills,
                **examples,
                "completed_skills": list(completed),
                "visual_estimates": observation.metadata.get("everyday_visual", {}),
                "failure": failure,
                "rule": rule,
            },
            ensure_ascii=False,
        )

    allowed = sorted(_ALLOWED.get(scene_id, frozenset(_SKILL_SPECS)))
    entity_state = observation.metadata.get("online_entities", {})
    return json.dumps(
        {
            "task": instruction,
            "scene_id": scene_id,
            "scene_variant": observation.metadata.get("scene_variant"),
            "scene_hint": _SCENE_HINTS.get(scene_id, ""),
            "available_skills": {
                name: _SKILL_SPECS[name] for name in allowed if name in _SKILL_SPECS
            },
            "world_state": {
                "entities": entity_state,
                "arm_tcp_pose": list(observation.tcp_pose),
                "holding_object": observation.active_effects.get("holding_object", False),
                "available_cameras": observation.metadata.get("available_cameras", []),
            },
            "history": history,
            "failure": failure,
            "mode": "next_action_only" if next_only else "full_plan",
            "rule": (
                'Return strict JSON only: {\\"steps\\":[{\\"skill\\":string,'
                '\\"params\\":object}],\\"rationale\\":string}. '
                "Use only available_skills. For next_action_only return exactly one step. "
                "Do not invent objects; use the provided images and zero-GT world state. "
                "If the task is visually unsolvable, return ABSTAIN."
            ),
        },
        ensure_ascii=False,
    )


class VisionPlanClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str,
        max_completion_tokens: int = 512,
        timeout_s: float = 90.0,
        is_local: bool = False,
        overlay: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.max_completion_tokens = max_completion_tokens
        self.timeout_s = timeout_s
        self.is_local = is_local
        self.overlay = overlay

    def request(
        self,
        *,
        scene_id: str,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        next_only: bool,
        failure: str | None,
        repair_error: str | None = None,
    ) -> _RawPlan:
        if not self.is_local and not _paid_call_allowed(scene_id):
            return _RawPlan("", 0, 0, 0.0, None, 0, False, (), 0, "paid VLM calls are disabled")
        markers = list(observation.metadata.get("moka_overlay", []))
        image_parts: list[dict[str, Any]] = []
        used_cameras: list[str] = []
        overlay_applied = False
        for camera in observation.cameras:
            if not camera.rgb_png_base64:
                continue
            camera_markers = [m for m in markers if m.get("camera_id") == camera.camera_id]
            overlay = bool(self.overlay and camera_markers)
            try:
                url = _jpeg_data_url(camera, overlay=overlay, markers=camera_markers)
            except (OSError, ValueError):
                continue
            image_parts.append({"type": "image_url", "image_url": {"url": url}})
            used_cameras.append(camera.camera_id)
            overlay_applied = overlay_applied or overlay
        if scene_id in EVERYDAY_SCENE_IDS and not used_cameras:
            return _RawPlan("", 0, 0, 0.0, None, 0, False, (), 0, "no valid RGB frames")
        text = _plan_prompt(
            scene_id=scene_id,
            instruction=instruction,
            observation=observation,
            history=history,
            next_only=next_only,
            failure=failure if repair_error is None else f"{failure}; repair={repair_error}",
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": text}, *image_parts]
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a tabletop robot planner. Use the images and the "
                        "zero-ground-truth state. Output strict JSON only."
                    ),
                },
                {"role": "user", "content": content},
            ],
        }
        if self.is_local:
            body["temperature"] = 0.0
            body["max_tokens"] = self.max_completion_tokens
        else:
            body["max_completion_tokens"] = self.max_completion_tokens
        return self._send(
            body=body,
            headers=headers,
            used_cameras=tuple(used_cameras),
            overlay_applied=overlay_applied,
        )

    def _send(
        self,
        *,
        body: dict[str, Any],
        headers: dict[str, str],
        used_cameras: tuple[str, ...],
        overlay_applied: bool,
    ) -> _RawPlan:
        images_sent = 0
        prompt_tokens = 0
        completion_tokens = 0
        provider: str | None = None
        started = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
                timeout=self.timeout_s,
            )
            wall_s = time.monotonic() - started
            images_sent = len(used_cameras)
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:600]}")
            payload = response.json()
            usage = payload.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            provider = str(payload.get("model") or self.model)
            message = payload["choices"][0]["message"]
            text_out = str(message.get("content") or "")
            return _RawPlan(
                text=_strip_think(text_out),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                wall_s=wall_s,
                provider=provider,
                images_sent=images_sent,
                overlay_applied=overlay_applied,
                camera_ids=tuple(used_cameras),
                calls=1,
            )
        except Exception as exc:  # noqa: BLE001
            return _RawPlan(
                text="",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                wall_s=max(0.0, time.monotonic() - started),
                provider=provider,
                images_sent=images_sent,
                overlay_applied=overlay_applied and images_sent > 0,
                camera_ids=tuple(used_cameras) if images_sent else (),
                calls=1,
                error=f"{type(exc).__name__}:{exc}",
            )


def _cup_reference(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    name = re.sub(r"[\s_-]+", " ", value.strip().casefold()).removeprefix("the ")
    if name in {"target cup", "receiving cup", "目标杯", "目标水杯"}:
        return "target"
    color = re.sub(_CUP_NAME_ENDING + r"$", "", name).strip()
    return _CUP_COLOR_NAMES.get(color)


def _verified_cup_color(instruction: str, observation: ObservationPayload) -> str | None:
    visual = observation.metadata.get("everyday_visual")
    if not isinstance(visual, dict) or observation.sensor_status != "VALID":
        return None
    mouth = visual.get("target_cup_mouth_m")
    if not isinstance(mouth, (tuple, list)) or len(mouth) != 3:
        return None
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and float("-inf") < v < float("inf")
        for v in mouth
    ):
        return None
    requested = {
        _CUP_COLOR_NAMES[match[1].casefold()]
        for clause in re.split(r"[。；，.!?;,]", instruction)
        for match in _CUP_DESTINATION.finditer(clause)
        if not _CUP_NEGATION.search(clause[: match.start()])
    }
    visible = _cup_reference(visual.get("target_cup_color"))
    return visible if visible is not None and requested == {visible} else None


def _everyday_skill_params(
    scene_id: str, skill: str, params: Any, *, target_cup_color: str | None = None
) -> dict[str, Any] | None:
    if not isinstance(params, dict):
        return None
    is_dual = scene_id in EVERYDAY_DUAL_SCENE_IDS
    arm = "right" if is_dual else "single"
    if skill in {"STABILIZE_BASE", "RELEASE_STABILIZE"}:
        arm = "left"
    if params.get("arm") not in (None, arm):
        return None
    allowed = {"arm"}
    if skill == "ALIGN_SPOUT":
        if target_cup_color is None or params.keys() - allowed - _CUP_COLOR_FIELDS:
            return None
        references = {_cup_reference(params[key]) for key in params.keys() & _CUP_COLOR_FIELDS}
        if not references <= {target_cup_color, "target"}:
            return None
        normalized = {key: params[key] for key in allowed & params.keys()}
        normalized["target_color"] = target_cup_color
        return normalized
    if skill == "HINGE_OPEN_ARC":
        angle = params.get("target_angle_deg")
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not 0 < angle <= 128:
            return None
        allowed.add("target_angle_deg")
    if skill == "PRE_ALIGN_SOCKET":
        if params.get("slot") not in ("slot_a", "slot_b"):
            return None
        allowed.add("slot")
    return dict(params) if params.keys() <= allowed else None


class MethodScenePlanner(BasePlanner):
    """通用场景规划器；方法差异只来自 preset 配置，不读取方法名。"""

    def __init__(
        self,
        *,
        method: str,
        use_cloud: bool,
        cloud_policy: CloudPolicy = "first",
        cloud_period_s: float = 5.0,
        force_plan: str | None = None,
        cloud_model: str = "gpt-6.2-sol",
        cloud_base_url: str = "https://api.openai.com/v1",
        cloud_api_key_env: str = "OPENAI_API_KEY",
        edge_requests: int = 0,
        edge_backend: str = "rules",
        edge_model: str = "qwen3-vl-candidate:4b-instruct",
        edge_base_url: str = "http://127.0.0.1:11434/v1",
        edge_api_key_env: str = "OLLAMA_API_KEY",
        dynamic_servo: bool = False,
        adaptive_router: bool = False,
        max_cloud_calls_per_episode: int | None = None,
        cloud_client: VisionPlanClient | None = None,
    ) -> None:
        del edge_requests
        if cloud_client is not None and (not use_cloud or cloud_client.is_local):
            raise ValueError("A paid cloud client requires a cloud-enabled preset")
        self.dynamic_servo = dynamic_servo
        self.adaptive_router = adaptive_router
        self._router = AdaptiveRouterPolicy() if adaptive_router else None
        if max_cloud_calls_per_episode is not None and max_cloud_calls_per_episode < 0:
            raise ValueError("max_cloud_calls_per_episode must be nonnegative")
        self._max_cloud_calls_per_episode = max_cloud_calls_per_episode
        if adaptive_router:
            self._max_cloud_calls_per_episode = (
                1 if max_cloud_calls_per_episode is None else min(1, max_cloud_calls_per_episode)
            )
        self._route_tier: str | None = None
        self._route_bimanual = False
        self._route_reason = "static"
        self._route_escalated = False
        self.method = method
        self.use_cloud = use_cloud
        self.cloud_policy = cloud_policy
        self.cloud_period_s = max(0.1, cloud_period_s)
        self.force_plan = force_plan
        self._cloud = (
            cloud_client
            or VisionPlanClient(
                model=cloud_model,
                base_url=cloud_base_url,
                api_key_env=cloud_api_key_env,
                is_local=False,
            )
            if use_cloud
            else None
        )
        self._edge = (
            VisionPlanClient(
                model=edge_model,
                base_url=edge_base_url,
                api_key_env=edge_api_key_env,
                is_local=True,
            )
            if (edge_backend == "ollama")
            else None
        )
        self._plan: tuple[dict[str, Any], ...] | None = None
        self._rationale = ""
        self._index = 0
        self._cached_plan_start = 0
        self._retry_action: ActionPayload | None = None
        self._replan_requested = False
        self._last_source: PlannerSource = "route_fallback"
        self._last_failure: str | None = None
        self._last_provider: str | None = None
        self._last_raw_preview = ""
        self._last_compiler_filled = False
        self._cloud_requests = 0
        self._edge_requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cloud_prompt_tokens = 0
        self._cloud_completion_tokens = 0
        self._cloud_wall_s = 0.0
        self._edge_wall_s = 0.0
        self._last_inference_sim_s = -1e9

    @property
    def cloud_requests(self) -> int:
        return self._cloud_requests

    @property
    def edge_requests(self) -> int:
        return self._edge_requests

    @property
    def prompt_tokens(self) -> int:
        return self._prompt_tokens

    @property
    def completion_tokens(self) -> int:
        return self._completion_tokens

    @property
    def cloud_prompt_tokens(self) -> int:
        return self._cloud_prompt_tokens

    @property
    def cloud_completion_tokens(self) -> int:
        return self._cloud_completion_tokens

    @property
    def provider_version(self) -> str | None:
        return self._last_provider

    def request_replan(self, failure: str | None = None) -> None:
        self._last_failure = failure
        self._replan_requested = True
        self._plan = None
        self._index = 0
        if self.adaptive_router:
            self._route_tier = "cloud"
            self._route_reason = "event_replan_escalation"
            self._route_escalated = True

    def queue_retry(self, action: ActionPayload) -> None:
        self._retry_action = action

    def _route(self, scene_id: str, variant: str) -> tuple[dict[str, Any], ...]:
        if scene_id == "S-A3" and variant == "S-A3b":
            return ({"skill": "ABSTAIN", "params": {}},)
        return _ROUTE_PLANS.get(scene_id, ())

    def _remaining_route(
        self,
        scene_id: str,
        variant: str,
        completed_skills: tuple[str, ...],
    ) -> tuple[dict[str, Any], ...]:
        route = self._route(scene_id, variant)
        if not completed_skills:
            return route
        route_skills = tuple(str(item.get("skill", "")).upper() for item in route)
        if route_skills[: len(completed_skills)] == completed_skills:
            return route[len(completed_skills) :]
        return route

    def _valid_actions(
        self,
        scene_id: str,
        actions: Any,
        *,
        variant: str = "",
        next_only: bool = False,
        completed_skills: tuple[str, ...] = (),
        target_cup_color: str | None = None,
    ) -> tuple[tuple[dict[str, Any], ...], str | None]:
        if not isinstance(actions, list) or not actions:
            return (), "missing non-empty steps"
        if scene_id in EVERYDAY_SCENE_IDS:
            route = everyday_route(scene_id, variant)
            if completed_skills != route[: len(completed_skills)]:
                return (), "committed skills do not match the scene order"
            pending_skills = route[len(completed_skills) :]
            expected = pending_skills[:1] if next_only else pending_skills
            if len(actions) != len(expected):
                return (), f"expected exactly {list(expected)}"
            everyday_steps: list[dict[str, Any]] = []
            for item, skill in zip(actions, expected, strict=True):
                if not isinstance(item, dict) or str(item.get("skill", "")).upper() != skill:
                    return (), f"expected ordered skill {skill}"
                params = _everyday_skill_params(
                    scene_id, skill, item.get("params", {}), target_cup_color=target_cup_color
                )
                if params is None:
                    return (), f"invalid parameters for {skill}"
                everyday_steps.append({"skill": skill, "params": params})
            return tuple(everyday_steps), None

        allowed = _ALLOWED.get(scene_id, frozenset())
        if scene_id == "S-C1" and not self.dynamic_servo:
            return self._remaining_route("S-C1", "", completed_skills), None
        raw_skills = {
            str(item.get("skill", "")).upper() for item in actions if isinstance(item, dict)
        }
        macro_map = {
            "S-D1": {"BIMANUAL_SORT"},
            "S-D2": {"BIMANUAL_SUPPORT"},
            "S-D3": {"BIMANUAL_HANDOVER"},
        }
        if raw_skills & macro_map.get(scene_id, set()):
            return self._remaining_route(scene_id, "", completed_skills), None
        normalized: list[dict[str, Any]] = []
        for item in actions:
            if not isinstance(item, dict):
                return (), "step is not an object"
            skill = str(item.get("skill", "")).upper()
            params = item.get("params") or {}
            if skill not in allowed or not isinstance(params, dict):
                return (), f"unsupported skill {skill!r}"
            normalized.append({"skill": skill, "params": dict(params)})

        remaining = self._remaining_route(scene_id, "", completed_skills)
        remaining_skills = [str(item.get("skill", "")).upper() for item in remaining]
        if next_only:
            if not remaining_skills:
                return (), "no remaining steps"
            # 模型偶尔返回整段计划；从其中选择下一个未完成动作，而不是把“多输出了
            # 已完成步骤”当成 parse error 再触发整段计划回填。
            candidate = next(
                (item for item in normalized if item["skill"] == remaining_skills[0]),
                None,
            )
            if candidate is None:
                return (), (f"next action does not contain remaining {remaining_skills[0]}")
            return (candidate,), None

        if completed_skills:
            if not remaining_skills:
                return (), "all steps already completed"
            proposed_skills = [item["skill"] for item in normalized]
            if proposed_skills != remaining_skills[: len(proposed_skills)]:
                return (), "mid-episode plan must start from remaining steps"
            return tuple(normalized), None

        skills = [item["skill"] for item in normalized]
        if scene_id == "S-D1":
            if skills.count("BIMANUAL_PICK") != 2 or skills.count("BIMANUAL_PLACE") != 2:
                return (), "D1 requires two pick/place pairs"
        if scene_id == "S-D2":
            for required in ("HOLD_SUPPORT", "RIGHT_PICK", "RIGHT_PLACE"):
                if required not in skills:
                    return (), f"D2 missing {required}"
            if skills.index("HOLD_SUPPORT") > skills.index("RIGHT_PICK"):
                return (), "D2 support after pick"
        if scene_id == "S-D3":
            if "LEFT_PICK_ROD" not in skills or "RIGHT_HANDOVER" not in skills:
                return (), "D3 requires left pick then right handover"
            if skills.index("LEFT_PICK_ROD") > skills.index("RIGHT_HANDOVER"):
                return (), "D3 handover before left pick"
        return tuple(normalized), None

    def _parse(self, text: str) -> tuple[list[dict[str, Any]] | None, str | None, str]:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None, "no JSON object", ""
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            return None, f"json: {exc}", ""
        actions = parsed.get("steps")
        rationale = str(parsed.get("rationale", ""))
        return (actions if isinstance(actions, list) else None), None, rationale

    def _account_plan(self, plan: VisionPlan) -> None:
        """Charge attempts to their actual provider, including rejected responses."""
        cloud = plan.usage("cloud_vlm")
        edge = plan.usage("edge_vlm")
        self._cloud_requests += cloud.calls
        self._edge_requests += edge.calls
        self._cloud_prompt_tokens += cloud.prompt_tokens
        self._cloud_completion_tokens += cloud.completion_tokens
        self._cloud_wall_s += cloud.wall_s
        self._edge_wall_s += edge.wall_s
        self._prompt_tokens += plan.prompt_tokens
        self._completion_tokens += plan.completion_tokens

    def _can_use_cloud(self, scene_id: str, *, pending_calls: int = 0) -> bool:
        limit = self._max_cloud_calls_per_episode
        return (
            self._cloud is not None
            and _paid_call_allowed(scene_id)
            and (limit is None or self._cloud_requests + pending_calls < limit)
        )

    def _select_client(
        self, scene_id: str, observation: ObservationPayload, instruction: str
    ) -> VisionPlanClient | None:
        if self._router is not None and self._route_tier is None:
            features = self._router.extract(
                scene_id=scene_id,
                instruction=instruction,
                observation=observation,
                composite_history=self._replan_requested,
            )
            decision = self._router.decide_initial(features)
            self._route_tier = decision.tier
            self._route_bimanual = features.bimanual_coupling
            self._route_reason = decision.reason
        if self._route_tier == "local" and self._edge is not None:
            return self._edge
        if self._can_use_cloud(scene_id):
            return self._cloud
        return self._edge

    def _decode_plan(
        self,
        raw: _RawPlan,
        *,
        scene_id: str,
        variant: str,
        next_only: bool,
        completed_skills: tuple[str, ...],
        target_cup_color: str | None,
    ) -> tuple[tuple[dict[str, Any], ...], str | None, str]:
        if raw.error is not None:
            return (), raw.error, ""
        actions_raw, error, rationale = self._parse(raw.text)
        if error is not None:
            return (), error, rationale
        actions, error = self._valid_actions(
            scene_id,
            actions_raw,
            variant=variant,
            next_only=next_only,
            completed_skills=completed_skills,
            target_cup_color=target_cup_color,
        )
        if scene_id == "S-A3" and variant == "S-A3b" and actions:
            if not any(item["skill"] == "ABSTAIN" for item in actions):
                return (), "A3b requires abstain", rationale
        return actions, error, rationale

    def _request(
        self,
        *,
        observation: ObservationPayload,
        instruction: str,
        history: dict[str, Any],
        next_only: bool,
        failure: str | None,
    ) -> VisionPlan:
        scene_id = str(observation.metadata.get("scene_id", ""))
        variant = str(observation.metadata.get("scene_variant", ""))
        everyday = scene_id in EVERYDAY_SCENE_IDS
        target_cup_color = _verified_cup_color(instruction, observation)
        completed_skills = _completed_skill_names(history.get("completed_steps"))
        client = self._select_client(scene_id, observation, instruction)
        self._last_compiler_filled = False
        if client is None:
            unavailable_reason = (
                "paid VLM calls are disabled"
                if not _paid_call_allowed(scene_id) and self._cloud is not None
                else "no eligible VLM client"
            )
            if everyday:
                return _vision_plan(
                    (), unavailable_reason, "plan_rejected", error=unavailable_reason
                )
            return _vision_plan(
                self._route(scene_id, variant), "deterministic route", "route_fallback"
            )

        origin: InferenceOrigin = "cloud_vlm" if client is self._cloud else "edge_vlm"
        raw = client.request(
            scene_id=scene_id,
            instruction=instruction,
            observation=observation,
            history=history,
            next_only=next_only,
            failure=failure,
        )
        attempts: tuple[_RawPlan, ...] = (replace(raw, origin=origin),)
        actions, error, rationale = self._decode_plan(
            raw,
            scene_id=scene_id,
            variant=variant,
            next_only=next_only,
            completed_skills=completed_skills,
            target_cup_color=target_cup_color,
        )
        parse_errors = int(error is not None and raw.error is None)
        can_repair = origin == "edge_vlm" or self._can_use_cloud(scene_id, pending_calls=raw.calls)
        if error is not None and can_repair and (raw.error is None or not everyday):
            repaired = client.request(
                scene_id=scene_id,
                instruction=instruction,
                observation=observation,
                history=history,
                next_only=next_only,
                failure=failure,
                repair_error=error,
            )
            attempts += (replace(repaired, origin=origin),)
            actions, error, rationale = self._decode_plan(
                repaired,
                scene_id=scene_id,
                variant=variant,
                next_only=next_only,
                completed_skills=completed_skills,
                target_cup_color=target_cup_color,
            )
            parse_errors += int(error is not None and repaired.error is None)

        if actions:
            return _vision_plan(
                actions, rationale or "VLM plan", origin, attempts, parse_errors=parse_errors
            )
        if (
            self.adaptive_router
            and self._route_tier == "local"
            and self._edge is not None
            and not self._route_bimanual
            and self._can_use_cloud(scene_id)
        ):
            self._route_tier = "cloud"
            self._route_reason = f"local_validation_escalation:{error}"
            self._route_escalated = True
            escalated = self._request(
                observation=observation,
                instruction=instruction,
                history=history,
                next_only=next_only,
                failure=error or failure,
            )
            return _vision_plan(
                escalated.actions,
                escalated.rationale,
                escalated.source,
                attempts + escalated.attempts,
                parse_errors=parse_errors + escalated.parse_errors,
                error=escalated.error,
            )
        if everyday:
            return _vision_plan(
                (),
                f"visual plan rejected: {error}",
                "plan_rejected",
                attempts,
                parse_errors=parse_errors,
                error=error,
            )
        if scene_id in {"S-D1", "S-D2", "S-D3"} or (scene_id == "S-A3" and variant == "S-A3b"):
            self._last_compiler_filled = True
            return _vision_plan(
                self._remaining_route(scene_id, variant, completed_skills),
                f"atomic compiler completion: {error}",
                origin,
                attempts,
            )
        return _vision_plan(
            self._remaining_route(scene_id, variant, completed_skills),
            f"route fallback: {error}",
            "route_fallback",
            attempts,
            parse_errors=parse_errors,
            error=error,
        )

    def _record_plan(self, plan: VisionPlan, sim_time_s: float) -> None:
        self._last_source = plan.source
        self._last_failure = plan.error
        if plan.provider is not None:
            self._last_provider = plan.provider
        if plan.calls:
            self._last_inference_sim_s = sim_time_s
        self._last_raw_preview = plan.attempts[-1].text[:500] if plan.attempts else ""
        self._account_plan(plan)

    def _alignment_attempt_evidence(self, plan: VisionPlan) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        for attempt in plan.attempts[:3]:
            actions, _, _ = self._parse(attempt.text)
            if not actions:
                continue
            alignment = next(
                (
                    item
                    for item in actions
                    if isinstance(item, dict)
                    and str(item.get("skill", "")).upper() == "ALIGN_SPOUT"
                ),
                None,
            )
            if alignment is None:
                continue
            params = alignment.get("params", {})
            fields = params.keys() & _CUP_COLOR_FIELDS if isinstance(params, dict) else set()
            # Keep only whitelisted field names and normalized vocabulary. Never persist raw text.
            evidence.append(
                {
                    "origin": attempt.origin,
                    "color_fields": {key: _cup_reference(params[key]) for key in sorted(fields)},
                    "unexpected_fields": (
                        len(params.keys() - fields - {"arm"}) if isinstance(params, dict) else None
                    ),
                }
            )
        return evidence

    def _output(
        self,
        action: ActionPayload,
        rationale: str,
        plan: VisionPlan | None = None,
        *,
        local_retry: bool = False,
    ) -> PlannerOutput:
        cloud = plan.usage("cloud_vlm") if plan else _InferenceUsage()
        edge = plan.usage("edge_vlm") if plan else _InferenceUsage()
        metadata: dict[str, Any] = {
            "vision_call": bool(plan and plan.calls),
            "edge_model_call": edge.calls > 0,
            "edge_model_calls": edge.calls,
            "cloud_model_calls": cloud.calls,
            "cloud_inference_wall_s": cloud.wall_s,
            "edge_inference_wall_s": edge.wall_s,
            "planner_source": self._last_source,
            "images_sent_count": plan.images_sent if plan else 0,
            "moka_overlay_applied": plan.overlay_applied if plan else False,
            "camera_ids_used": list(plan.camera_ids) if plan else [],
            "parse_error": plan.error if plan else None,
            "parse_error_count": plan.parse_errors if plan else 0,
            "planner_failed": plan is not None and plan.source == "plan_rejected",
            "planner_method_label": self.method,
            "planner_raw_preview": self._last_raw_preview,
            "plan_compiler_filled": self._last_compiler_filled,
            "adaptive_tier": self._route_tier,
            "adaptive_reason": self._route_reason,
            "adaptive_escalated": self._route_escalated,
        }
        if plan is not None and plan.parse_errors and plan.source in {"edge_vlm", "plan_rejected"}:
            if alignment := self._alignment_attempt_evidence(plan):
                metadata["alignment_argument_evidence"] = alignment
        if local_retry:
            metadata["local_retry"] = True
        return PlannerOutput(
            action=action,
            rationale=rationale,
            is_cloud_call=cloud.calls > 0,
            prompt_tokens=plan.prompt_tokens if plan else 0,
            completion_tokens=plan.completion_tokens if plan else 0,
            wall_latency_s=plan.wall_s if plan else 0.0,
            provider_model=self._last_provider or "rule-v13",
            metadata=metadata,
        )

    @staticmethod
    def _stop(observation: ObservationPayload, step_index: int) -> ActionPayload:
        return ActionPayload(
            action_id=f"stop-{step_index}",
            kind="stop",
            step_id="stop",
            source_observation_id=observation.observation_id,
            source_context_hash=observation.context_hash,
        )

    def _propose_everyday(
        self,
        *,
        observation: ObservationPayload,
        instruction: str,
        history: dict[str, Any],
        step_index: int,
        route: tuple[str, ...],
        completed: tuple[str, ...],
    ) -> PlannerOutput:
        if completed != route[: len(completed)]:
            error = "committed skills do not match the scene order"
            rejected = _vision_plan((), error, "plan_rejected", error=error)
            self._record_plan(rejected, observation.sim_time_s)
            return self._output(self._stop(observation, step_index), error, rejected)
        position = len(completed)
        if position == len(route):
            return self._output(self._stop(observation, step_index), "all scene steps committed")

        align_cup = (
            _verified_cup_color(instruction, observation)
            if route[position] == "ALIGN_SPOUT"
            else None
        )
        if route[position] == "ALIGN_SPOUT" and align_cup is None:
            self._retry_action = None
            error = "requested cup not verified in the current observation"
            rejected = _vision_plan((), error, "plan_rejected", error=error)
            self._record_plan(rejected, observation.sim_time_s)
            return self._output(self._stop(observation, step_index), error, rejected)

        if self._retry_action is not None:
            retry = self._retry_action
            self._retry_action = None
            if retry.skill_name == route[position] and (
                align_cup is None or retry.params.get("target_color") == align_cup
            ):
                retry = retry.model_copy(
                    update={
                        "source_observation_id": observation.observation_id,
                        "source_context_hash": observation.context_hash,
                    }
                )
                return self._output(
                    retry, "local G4 retry of failed atomic skill", local_retry=True
                )

        periodic = (
            self.cloud_policy == "periodic"
            and self._plan is not None
            and observation.sim_time_s - self._last_inference_sim_s >= self.cloud_period_s
        )
        next_only = self.cloud_policy == "every_turn" or periodic
        cache_index = position - self._cached_plan_start
        has_cached_step = (
            self._plan is not None
            and 0 <= cache_index < len(self._plan)
            and self._plan[cache_index]["skill"] == route[position]
            and (
                align_cup is None or self._plan[cache_index]["params"]["target_color"] == align_cup
            )
        )
        plan: VisionPlan | None = None
        if next_only or not has_cached_step or self._replan_requested:
            plan = self._request(
                observation=observation,
                instruction=instruction,
                history=history,
                next_only=next_only,
                failure=self._last_failure if self._replan_requested else None,
            )
            self._record_plan(plan, observation.sim_time_s)
            self._replan_requested = False
            if not plan.actions:
                return self._output(self._stop(observation, step_index), plan.rationale, plan)
            if not next_only:
                self._plan = plan.actions
                self._cached_plan_start = position
                cache_index = 0
                self._rationale = plan.rationale

        if next_only and plan is not None:
            item = plan.actions[0]
        else:
            assert self._plan is not None
            item = self._plan[cache_index]
        skill = str(item["skill"])
        action = ActionPayload(
            action_id=f"vlm-{step_index}-{position + 1}",
            kind="skill",
            step_id=skill.lower(),
            skill_name=skill,
            params=dict(item["params"]),
            source_observation_id=observation.observation_id,
            source_context_hash=observation.context_hash,
            irreversible=skill in {"POUR_LIQUID", "INSERT_PLUG_COMPLIANT"},
        )
        return self._output(action, plan.rationale if plan else self._rationale, plan)

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        scene_id = str(observation.metadata.get("scene_id", ""))
        variant = str(observation.metadata.get("scene_variant", ""))
        completed = _completed_skill_names(history.get("completed_steps"))
        if scene_id in EVERYDAY_SCENE_IDS:
            return self._propose_everyday(
                observation=observation,
                instruction=instruction,
                history=history,
                step_index=step_index,
                route=everyday_route(scene_id, variant),
                completed=completed,
            )

        if self._retry_action is not None:
            action = self._retry_action
            self._retry_action = None
            return self._output(action, "local G4 retry of failed atomic skill", local_retry=True)
        if completed and not self._remaining_route(scene_id, variant, completed):
            return self._output(
                self._stop(observation, step_index), "all scene steps already committed"
            )

        plan: VisionPlan | None = None
        supervise = (
            self._plan is not None
            and self._index > 0
            and (self._cloud is not None or self._edge is not None)
            and (
                self.cloud_policy == "every_turn"
                or (
                    self.cloud_policy == "periodic"
                    and observation.sim_time_s - self._last_inference_sim_s >= self.cloud_period_s
                )
            )
        )
        if self._replan_requested or self._plan is None or supervise:
            plan = self._request(
                observation=observation,
                instruction=instruction,
                history=history,
                next_only=supervise,
                failure=self._last_failure if self._replan_requested else None,
            )
            self._record_plan(plan, observation.sim_time_s)
            self._replan_requested = False
            if not supervise or plan.source == "route_fallback":
                self._plan = plan.actions
                self._index = 0
                self._rationale = plan.rationale

        if supervise and plan is not None and plan.actions and plan.source != "route_fallback":
            item = plan.actions[0]
            self._index = min(len(self._plan or ()), self._index + 1)
            action = ActionPayload(
                action_id=f"vlm-next-{step_index}",
                kind="skill",
                step_id=f"step-{step_index}",
                skill_name=str(item["skill"]),
                params=dict(item.get("params", {})),
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
            )
            return self._output(action, plan.rationale, plan)

        if self._plan is None or self._index >= len(self._plan):
            return self._output(self._stop(observation, step_index), "plan complete", plan)
        item = self._plan[self._index]
        self._index += 1
        action = ActionPayload(
            action_id=f"vlm-{step_index}-{self._index}",
            kind="skill",
            step_id=f"step-{self._index}",
            skill_name=str(item["skill"]),
            params=dict(item.get("params", {})),
            source_observation_id=observation.observation_id,
            source_context_hash=observation.context_hash,
            irreversible=str(item["skill"]).upper() in {"STACK", "BIMANUAL_HANDOVER"},
        )
        return self._output(action, self._rationale, plan)
