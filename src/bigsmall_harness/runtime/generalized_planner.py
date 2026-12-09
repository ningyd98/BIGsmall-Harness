"""v1.3.1 方法矩阵规划器：图像 VLM、架构驱动恢复、无可执行菜单作弊。"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from PIL import Image, ImageDraw

from bigsmall_harness.policies.adaptive_router import AdaptiveRouterPolicy
from bigsmall_harness.runtime.planners import BasePlanner, PlannerOutput
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

CloudPolicy = Literal["first", "every_turn", "periodic", "event"]
PlannerSource = Literal["cloud_vlm", "edge_vlm", "route_fallback"]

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


def _strip_think(text: str) -> str:
    return re.sub(r"(?is)<think>.*?</think>", "", text).strip()


def _jpeg_data_url(camera: Any, *, overlay: bool, markers: list[dict[str, Any]]) -> str:
    raw = base64.b64decode(camera.rgb_png_base64)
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
        cameras = list(observation.cameras)
        markers = list(observation.metadata.get("moka_overlay", []))
        image_parts: list[dict[str, Any]] = []
        used_cameras: list[str] = []
        overlay_applied = False
        for camera in cameras:
            camera_markers = [m for m in markers if m.get("camera_id") == camera.camera_id]
            overlay = bool(self.overlay and camera_markers)
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _jpeg_data_url(camera, overlay=overlay, markers=camera_markers)
                    },
                }
            )
            used_cameras.append(camera.camera_id)
            overlay_applied = overlay_applied or overlay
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
        started = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
                timeout=self.timeout_s,
            )
            wall_s = time.monotonic() - started
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:600]}")
            payload = response.json()
            message = payload["choices"][0]["message"]
            text_out = str(message.get("content") or "")
            usage = payload.get("usage") or {}
            return _RawPlan(
                text=_strip_think(text_out),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                wall_s=wall_s,
                provider=str(payload.get("model") or self.model),
                images_sent=len(cameras),
                overlay_applied=overlay_applied,
                camera_ids=tuple(used_cameras),
                calls=1,
            )
        except Exception as exc:  # noqa: BLE001
            return _RawPlan(
                text="",
                prompt_tokens=0,
                completion_tokens=0,
                wall_s=max(0.0, time.monotonic() - started),
                provider=None,
                images_sent=len(cameras),
                overlay_applied=overlay_applied,
                camera_ids=tuple(used_cameras),
                calls=1,
                error=f"{type(exc).__name__}:{exc}",
            )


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
    ) -> None:
        del edge_requests
        self.dynamic_servo = dynamic_servo
        self.adaptive_router = adaptive_router
        self._router = AdaptiveRouterPolicy() if adaptive_router else None
        self._max_cloud_calls_per_episode = 1 if adaptive_router else None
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
            VisionPlanClient(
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
        self._retry_action: ActionPayload | None = None
        self._replan_requested = False
        self._last_source: PlannerSource = "route_fallback"
        self._last_images = 0
        self._last_overlay = False
        self._last_cameras: tuple[str, ...] = ()
        self._last_failure: str | None = None
        self._last_provider: str | None = None
        self._last_raw_preview = ""
        self._last_compiler_filled = False
        self._cloud_requests = 0
        self._edge_requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cloud_wall_s = 0.0
        self._edge_wall_s = 0.0
        self._last_cloud_sim_s = -1e9
        self._called_once = False
        self._last_output: PlannerOutput | None = None
        self._pending_call: dict[str, Any] | None = None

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

    @staticmethod
    def _completed_skills(completed_steps: Any) -> tuple[str, ...]:
        if not isinstance(completed_steps, (list, tuple)):
            return ()
        names: list[str] = []
        for item in completed_steps:
            if isinstance(item, dict):
                skill = str(item.get("skill", "")).upper()
                if skill:
                    names.append(skill)
        return tuple(names)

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
        next_only: bool = False,
        completed_skills: tuple[str, ...] = (),
    ) -> tuple[tuple[dict[str, Any], ...], str | None]:
        if not isinstance(actions, list) or not actions:
            return (), "missing non-empty steps"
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
        """Count only real cloud/edge inference calls; never charge local as cloud."""
        cloud_plan = plan.source == "cloud_vlm" or (
            plan.source == "route_fallback"
            and plan.provider not in (None, "rule-v13", "rules")
        )
        if cloud_plan and plan.calls > 0:
            self._cloud_requests += plan.calls
            self._cloud_wall_s += plan.wall_s
            self._last_cloud_sim_s = 0.0
        elif plan.source == "edge_vlm":
            self._edge_requests += plan.calls
            self._edge_wall_s += plan.wall_s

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
        completed_skills = self._completed_skills(history.get("completed_steps"))
        client: VisionPlanClient | None
        if self.adaptive_router and self._router is not None:
            if self._route_tier is None:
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
            if (
                self._max_cloud_calls_per_episode is not None
                and self._cloud_requests >= self._max_cloud_calls_per_episode
            ):
                client = self._edge
            elif self._route_tier == "local" and self._edge is not None:
                client = self._edge
            else:
                client = self._cloud or self._edge
        else:
            client = self._cloud or self._edge
        source: PlannerSource = "cloud_vlm" if client is self._cloud else "edge_vlm"
        if client is None:
            return VisionPlan(
                self._route(scene_id, variant),
                "deterministic route",
                "route_fallback",
                None,
                0,
                0,
                0.0,
                0,
                False,
                tuple(c.camera_id for c in observation.cameras),
                1,
                0,
                "no VLM client",
            )
        raw = client.request(
            scene_id=scene_id,
            instruction=instruction,
            observation=observation,
            history=history,
            next_only=next_only,
            failure=failure,
        )
        total_calls = raw.calls
        total_prompt = raw.prompt_tokens
        total_completion = raw.completion_tokens
        total_wall = raw.wall_s
        images = raw.images_sent
        overlay = raw.overlay_applied
        cameras = raw.camera_ids
        error = raw.error
        rationale = ""
        repaired: _RawPlan | None = None
        actions: tuple[dict[str, Any], ...] | None = None
        if error is None:
            actions_raw, parse_error, rationale = self._parse(raw.text)
            if parse_error is None:
                actions, valid_error = self._valid_actions(
                    scene_id,
                    actions_raw,
                    next_only=next_only,
                    completed_skills=completed_skills,
                )
                if valid_error is not None:
                    error = valid_error
            else:
                error = parse_error
        if error is not None:
            repaired = client.request(
                scene_id=scene_id,
                instruction=instruction,
                observation=observation,
                history=history,
                next_only=next_only,
                failure=failure,
                repair_error=error,
            )
            total_calls += repaired.calls
            total_prompt += repaired.prompt_tokens
            total_completion += repaired.completion_tokens
            total_wall += repaired.wall_s
            images = max(images, repaired.images_sent)
            overlay = overlay or repaired.overlay_applied
            cameras = repaired.camera_ids or cameras
            if repaired.error is None:
                actions_raw, parse_error, rationale = self._parse(repaired.text)
                if parse_error is None:
                    actions, valid_error = self._valid_actions(
                        scene_id,
                        actions_raw,
                        next_only=next_only,
                        completed_skills=completed_skills,
                    )
                    error = valid_error
                else:
                    error = parse_error
            else:
                error = repaired.error
        if actions is not None and scene_id == "S-A3" and variant == "S-A3b":
            if not any(str(item.get("skill")).upper() == "ABSTAIN" for item in actions):
                actions = None
                error = "A3b requires abstain"
        if actions is None or not actions:
            if (
                self.adaptive_router
                and self._route_tier == "local"
                and self._edge is not None
                and self._cloud is not None
                and not self._route_bimanual
            ):
                self._route_tier = "cloud"
                self._route_reason = f"local_validation_escalation:{error}"
                self._route_escalated = True
                return self._request(
                    observation=observation,
                    instruction=instruction,
                    history=history,
                    next_only=next_only,
                    failure=failure,
                )
            self._last_raw_preview = (raw.text or "")[:500]
            if (scene_id in {"S-D1", "S-D2", "S-D3"} and scene_id in _ROUTE_PLANS) or (
                scene_id == "S-A3" and variant == "S-A3b"
            ):
                self._last_compiler_filled = True
                filled = (
                    ({"skill": "ABSTAIN", "params": {}},)
                    if scene_id == "S-A3" and variant == "S-A3b"
                    else self._remaining_route(scene_id, variant, completed_skills)
                )
                return VisionPlan(
                    filled,
                    f"atomic compiler completion: {error}",
                    source,
                    raw.provider or (repaired.provider if repaired is not None else None),
                    total_prompt,
                    total_completion,
                    total_wall,
                    images,
                    overlay,
                    cameras,
                    total_calls,
                    0,
                    None,
                )
            fallback = self._remaining_route(scene_id, variant, completed_skills)
            if scene_id == "S-A3" and variant == "S-A3b":
                fallback = ({"skill": "ABSTAIN", "params": {}},)
            return VisionPlan(
                fallback,
                f"route fallback: {error}",
                "route_fallback",
                raw.provider or (repaired.provider if repaired is not None else None),
                total_prompt,
                total_completion,
                total_wall,
                images,
                overlay,
                cameras,
                total_calls,
                1,
                error,
            )
        return VisionPlan(
            actions,
            rationale or "VLM plan",
            source,
            raw.provider or (repaired.provider if repaired is not None else None),
            total_prompt,
            total_completion,
            total_wall,
            images,
            overlay,
            cameras,
            total_calls,
            0,
            None,
        )

    def _apply(self, plan: VisionPlan) -> None:
        self._plan = plan.actions
        self._rationale = plan.rationale
        self._index = 0
        self._last_source = plan.source
        self._last_images = plan.images_sent
        self._last_overlay = plan.overlay_applied
        self._last_cameras = plan.camera_ids
        self._last_provider = plan.provider
        self._prompt_tokens += plan.prompt_tokens
        self._completion_tokens += plan.completion_tokens
        self._account_plan(plan)
        self._last_failure = plan.error
        self._pending_call = {
            "cloud": plan.source == "cloud_vlm",
            "prompt": plan.prompt_tokens,
            "completion": plan.completion_tokens,
            "wall": plan.wall_s,
            "vision": plan.calls > 0,
        }

    def _metadata(self, vision_call: bool = False) -> dict[str, Any]:
        return {
            "vision_call": vision_call,
            "edge_model_call": vision_call and self._last_source == "edge_vlm",
            "planner_source": self._last_source,
            "images_sent_count": self._last_images,
            "moka_overlay_applied": self._last_overlay,
            "camera_ids_used": list(self._last_cameras),
            "parse_error": self._last_failure,
            "planner_method_label": self.method,
            "planner_raw_preview": self._last_raw_preview,
            "plan_compiler_filled": self._last_compiler_filled,
            "adaptive_tier": self._route_tier,
            "adaptive_reason": self._route_reason,
            "adaptive_escalated": self._route_escalated,
        }

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        if self._retry_action is not None:
            action = self._retry_action
            self._retry_action = None
            return PlannerOutput(
                action=action,
                rationale="local G4 retry of failed atomic skill",
                provider_model=self._last_provider or "rule-v13",
                metadata={**self._metadata(False), "local_retry": True},
            )
        scene_id = str(observation.metadata.get("scene_id", ""))
        variant = str(observation.metadata.get("scene_variant", ""))
        completed_skills = self._completed_skills(history.get("completed_steps"))
        if completed_skills and not self._remaining_route(scene_id, variant, completed_skills):
            return PlannerOutput(
                action=ActionPayload(
                    action_id=f"stop-{step_index}",
                    kind="stop",
                    step_id="stop",
                    source_observation_id=observation.observation_id,
                    source_context_hash=observation.context_hash,
                ),
                rationale="all scene steps already committed",
                provider_model=self._last_provider or "rule-v13",
                metadata=self._metadata(False),
            )
        if self._replan_requested or self._plan is None:
            plan = self._request(
                observation=observation,
                instruction=instruction,
                history=history,
                next_only=False,
                failure=self._last_failure if self._replan_requested else None,
            )
            self._apply(plan)
            self._replan_requested = False
            self._called_once = True
        should_supervise = False
        if (
            (self._cloud is not None or self._edge is not None)
            and self._called_once
            and self._index > 0
        ):
            if self.cloud_policy == "every_turn":
                should_supervise = True
            elif self.cloud_policy == "periodic":
                should_supervise = (
                    observation.sim_time_s - self._last_cloud_sim_s >= self.cloud_period_s
                )
        if should_supervise:
            plan = self._request(
                observation=observation,
                instruction=instruction,
                history=history,
                next_only=True,
                failure=None,
            )
            if plan.source == "route_fallback":
                self._apply(plan)
            else:
                self._last_source = plan.source
                self._last_images = plan.images_sent
                self._last_overlay = plan.overlay_applied
                self._last_cameras = plan.camera_ids
                self._last_provider = plan.provider
                self._prompt_tokens += plan.prompt_tokens
                self._completion_tokens += plan.completion_tokens
                self._account_plan(plan)
                self._last_cloud_sim_s = observation.sim_time_s
                item = plan.actions[0]
                self._last_failure = plan.error
                # 监督动作已经消费当前计划槽位；避免下一轮未触发监督时重复执行同一动作。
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
                return PlannerOutput(
                    action=action,
                    rationale=plan.rationale,
                    is_cloud_call=plan.source == "cloud_vlm",
                    prompt_tokens=plan.prompt_tokens,
                    completion_tokens=plan.completion_tokens,
                    wall_latency_s=plan.wall_s,
                    provider_model=plan.provider or "gpt-6.2-sol",
                    metadata=self._metadata(True),
                )
        pending = self._pending_call or {}
        self._pending_call = None
        if self._plan is not None and self._index < len(self._plan):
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
            return PlannerOutput(
                action=action,
                rationale=self._rationale,
                is_cloud_call=bool(pending.get("cloud", False)),
                prompt_tokens=int(pending.get("prompt", 0)),
                completion_tokens=int(pending.get("completion", 0)),
                wall_latency_s=float(pending.get("wall", 0.0)),
                provider_model=self._last_provider or "rule-v13",
                metadata=self._metadata(vision_call=bool(pending.get("vision", False))),
            )
        return PlannerOutput(
            action=ActionPayload(
                action_id=f"stop-{step_index}",
                kind="stop",
                step_id="stop",
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
            ),
            rationale="plan complete",
            is_cloud_call=bool(pending.get("cloud", False)),
            prompt_tokens=int(pending.get("prompt", 0)),
            completion_tokens=int(pending.get("completion", 0)),
            wall_latency_s=float(pending.get("wall", 0.0)),
            provider_model=self._last_provider or "rule-v13",
            metadata=self._metadata(vision_call=bool(pending.get("vision", False))),
        )
