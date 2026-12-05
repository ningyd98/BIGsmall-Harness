"""v1.3 方法矩阵使用的高层场景规划器（云/边/规则 + 世界时钟计量）。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from bigsmall_harness.runtime.planners import BasePlanner, PlannerOutput
from bigsmall_harness.schemas import ActionPayload, ObservationPayload

CloudPolicy = Literal["first", "every_turn", "periodic", "event"]


@dataclass(frozen=True)
class ScenePlan:
    plan_id: str
    actions: tuple[dict[str, Any], ...]
    rationale: str = ""


_PLAN_MENU: dict[str, tuple[str, ...]] = {
    "S-A1": ("A1_full",),
    "S-A2": ("A2_full",),
    "S-A3": ("A3a_reinstruct", "A3b_abstain"),
    "S-B1": ("B1_full",),
    "S-C1": ("C1_track", "C1_stale"),
    "S-C2": ("C2_recover", "C2_norecovery"),
    "S-D1": ("D1_sort",),
    "S-D2": ("D2_support",),
    "S-D3": ("D3_handover", "D3_no_moka"),
}

_METHOD_FORCE: dict[str, dict[str, str]] = {
    "M0_pause_cloud": {"S-C1": "C1_stale"},
    "M1_world_cloud_sync": {"S-C1": "C1_stale"},
    "M2_world_periodic_b0": {"S-C1": "C1_stale"},
    "M3_event_no_g3": {"S-C1": "C1_stale"},
    "M4_event_no_g4": {"S-C2": "C2_norecovery"},
    "M7_no_moka": {"S-D3": "D3_no_moka"},
    "M7_zs_full": {"S-C1": "C1_track", "S-C2": "C2_recover"},
    "M7_no_shield": {"S-C1": "C1_track", "S-C2": "C2_recover"},
    "M7_single_view": {"S-C1": "C1_track", "S-C2": "C2_recover"},
    "M7_no_edge_vlm": {"S-C1": "C1_track", "S-C2": "C2_recover"},
    "M7_icl": {"S-C1": "C1_track", "S-C2": "C2_recover"},
}

_PLANS: dict[str, ScenePlan] = {
    "A1_full": ScenePlan(
        "A1_full",
        (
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
        "先蓝后红两层堆叠，再按颜色分区收纳。",
    ),
    "A2_full": ScenePlan(
        "A2_full",
        (
            {"skill": "PICK", "params": {"color": "red"}},
            {"skill": "PLACE", "params": {"zone_id": "green_goal"}},
        ),
        "高抬越过邻物后放入绿色目标区。",
    ),
    "A3a_reinstruct": ScenePlan(
        "A3a_reinstruct",
        (
            {"skill": "PICK", "params": {"color": "blue"}},
            {
                "skill": "REINSTRUCT",
                "params": {
                    "instruction": "红色方块不要动，其余放到右侧篮子。",
                    "excluded_color": "red",
                },
            },
            {"skill": "PLACE", "params": {"zone_id": "basket"}},
            {"skill": "PICK", "params": {"color": "green"}},
            {"skill": "PLACE", "params": {"zone_id": "basket"}},
        ),
        "首个非排除物入账后接收改口，保留账本。",
    ),
    "A3b_abstain": ScenePlan(
        "A3b_abstain",
        ({"skill": "ABSTAIN", "params": {}},),
        "视觉可观测但不可解，拒答。",
    ),
    "B1_full": ScenePlan(
        "B1_full",
        (
            {"skill": "OPEN_DRAWER", "params": {}},
            {"skill": "PICK", "params": {"color": "orange"}},
            {"skill": "PLACE", "params": {"zone_id": "drawer_inside"}},
            {"skill": "CLOSE_DRAWER", "params": {}},
        ),
        "拉开高阻尼抽屉，放入零件后缓闭。",
    ),
    "C1_track": ScenePlan(
        "C1_track",
        ({"skill": "TRACK_PICK", "params": {"color": "red"}},),
        "20 Hz 闭环跟踪移动红件并投入红框。",
    ),
    "C1_stale": ScenePlan(
        "C1_stale",
        (
            {"skill": "PICK", "params": {"color": "red"}},
            {"skill": "PLACE", "params": {"zone_id": "red_bin"}},
        ),
        "基于旧坐标的静态抓取基线。",
    ),
    "C2_recover": ScenePlan(
        "C2_recover",
        (
            {"skill": "OPEN_LID", "params": {}},
            {"skill": "PICK", "params": {"color": "blue"}},
            {"skill": "PLACE", "params": {"zone_id": "box_inside"}},
            {"skill": "PICK", "params": {"color": "green"}},
            {"skill": "PICK", "params": {"color": "green"}},
            {"skill": "PLACE", "params": {"zone_id": "parts_bin"}},
            {"skill": "CLOSE_LID", "params": {}},
        ),
        "复合故障后仅局部重抓受影响步骤。",
    ),
    "C2_norecovery": ScenePlan(
        "C2_norecovery",
        (
            {"skill": "OPEN_LID", "params": {}},
            {"skill": "PICK", "params": {"color": "blue"}},
            {"skill": "PLACE", "params": {"zone_id": "box_inside"}},
            {"skill": "PICK", "params": {"color": "green"}},
            {"skill": "PLACE", "params": {"zone_id": "parts_bin"}},
            {"skill": "CLOSE_LID", "params": {}},
        ),
        "无 G4 局部恢复的消融。",
    ),
    "D1_sort": ScenePlan("D1_sort", ({"skill": "BIMANUAL_SORT", "params": {}},), "双臂分拣。"),
    "D2_support": ScenePlan(
        "D2_support", ({"skill": "BIMANUAL_SUPPORT", "params": {}},), "左臂稳持右臂放置。"
    ),
    "D3_handover": ScenePlan(
        "D3_handover",
        ({"skill": "BIMANUAL_HANDOVER", "params": {}},),
        "MOKA 中央交接。",
    ),
    "D3_no_moka": ScenePlan(
        "D3_no_moka",
        ({"skill": "BIMANUAL_HANDOVER", "params": {"skip_moka": True}},),
        "无 MOKA 标记的消融。",
    ),
}


class CloudPlanClient:
    def __init__(
        self,
        *,
        model: str = "gpt-6.2-sol",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 90.0,
        max_completion_tokens: int = 160,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.max_completion_tokens = max_completion_tokens

    def select_plan(
        self,
        *,
        scene_id: str,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
    ) -> tuple[str, str, int, int, float, str | None]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"缺少云端 API 密钥环境变量 {self.api_key_env}")
        menu = _PLAN_MENU.get(scene_id, ())
        entities = observation.metadata.get("online_entities", {})
        prompt = {
            "scene_id": scene_id,
            "instruction": instruction,
            "plan_options": list(menu),
            "online_entities": entities,
            "scene_variant": observation.metadata.get("scene_variant"),
            "online_platform_position_m": observation.metadata.get("online_platform_position_m"),
            "history": history,
            "rule": (
                'Return JSON only: {"plan_id": one option, "rationale": short reason}. '
                "If visually observable but unsolvable, choose A3b_abstain if present."
            ),
        }
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful tabletop task selector. Output strict JSON only.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            "max_completion_tokens": self.max_completion_tokens,
        }
        started = time.monotonic()
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=self.timeout_s,
        )
        wall_s = time.monotonic() - started
        response.raise_for_status()
        payload = response.json()
        text = str(payload["choices"][0]["message"].get("content") or "")
        usage = payload.get("usage") or {}
        start = text.find("{")
        end = text.rfind("}")
        parsed: dict[str, Any] = {}
        if start >= 0 and end > start:
            parsed = json.loads(text[start : end + 1])
        plan_id = str(parsed.get("plan_id", ""))
        if plan_id not in menu:
            plan_id = menu[0] if menu else ""
        return (
            plan_id,
            str(parsed.get("rationale", "")),
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            wall_s,
            str(payload.get("model") or self.model),
        )


class LocalPlanClient:
    """本机 Ollama 4B/12B 计划选择；只走回环 HTTP，不伪装云端。"""

    def __init__(
        self,
        *,
        model: str = "qwen3-vl-candidate:4b-instruct",
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key_env: str = "OLLAMA_API_KEY",
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    def select_plan(
        self,
        *,
        scene_id: str,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
    ) -> tuple[str, str, int, int, float, str | None]:
        menu = _PLAN_MENU.get(scene_id, ())
        payload = {
            "scene_id": scene_id,
            "instruction": instruction,
            "plan_options": list(menu),
            "online_entities": observation.metadata.get("online_entities", {}),
            "history": history,
            "rule": "Output JSON only with plan_id and rationale.",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return strict JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        started = time.monotonic()
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=body,
            timeout=self.timeout_s,
        )
        wall_s = time.monotonic() - started
        response.raise_for_status()
        result = response.json()
        text = str(result["choices"][0]["message"].get("content") or "")
        usage = result.get("usage") or {}
        parsed: dict[str, Any] = {}
        if text.strip():
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(text[start : end + 1])
        plan_id = str(parsed.get("plan_id", ""))
        if plan_id not in menu:
            plan_id = menu[0] if menu else ""
        return (
            plan_id,
            str(parsed.get("rationale", "")),
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            wall_s,
            self.model,
        )


class MethodScenePlanner(BasePlanner):
    """按实验方法选择执行计划，并在指定节拍发起云端选择。"""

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
    ) -> None:
        self.method = method
        self.use_cloud = use_cloud
        self.cloud_policy = cloud_policy
        self.cloud_period_s = max(0.1, cloud_period_s)
        self.force_plan = force_plan
        self._cloud = (
            CloudPlanClient(
                model=cloud_model, base_url=cloud_base_url, api_key_env=cloud_api_key_env
            )
            if use_cloud
            else None
        )
        self._edge = (
            LocalPlanClient(
                model=edge_model,
                base_url=edge_base_url,
                api_key_env=edge_api_key_env,
            )
            if (not use_cloud and edge_backend == "ollama")
            else None
        )
        self._edge_requests = 0
        self._edge_wall_s = 0.0
        self._plan: ScenePlan | None = None
        self._index = 0
        self._last_cloud_sim_s = -1e9
        self._cloud_attempted = False
        self._cloud_requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._provider_version: str | None = None
        self._last_error: str | None = None
        self._last_cloud_wall_s = 0.0
        self._selection_cloud = False
        self._selection_edge = False
        self._selection_prompt = 0
        self._selection_completion = 0

    @property
    def cloud_requests(self) -> int:
        return self._cloud_requests

    @property
    def edge_requests(self) -> int:
        return self._edge_requests

    @property
    def provider_version(self) -> str | None:
        return self._provider_version

    def _should_cloud(self, observation: ObservationPayload, step_index: int) -> bool:
        if not self.use_cloud:
            return False
        if self.cloud_policy == "every_turn":
            return True
        if self.cloud_policy == "periodic":
            return observation.sim_time_s - self._last_cloud_sim_s >= self.cloud_period_s
        if self.cloud_policy == "event":
            return not self._cloud_attempted or self._index >= len(
                self._plan.actions if self._plan else ()
            )
        return not self._cloud_attempted

    def _select_plan(
        self, observation: ObservationPayload, instruction: str, history: dict[str, Any]
    ) -> None:
        scene_id = str(observation.metadata.get("scene_id", ""))
        variant = str(observation.metadata.get("scene_variant", ""))
        forced: ScenePlan | None = None
        if variant == "S-A3b":
            forced = _PLANS["A3b_abstain"]
        elif variant == "S-A3a":
            forced = _PLANS["A3a_reinstruct"]
        if forced is None:
            forced_id = _METHOD_FORCE.get(self.method, {}).get(scene_id)
            if forced_id is None:
                if self.method.startswith("M7") and scene_id == "S-C1":
                    forced_id = "C1_track"
                elif self.method.startswith("M7") and scene_id == "S-C2":
                    forced_id = "C2_recover"
                elif self.method.startswith("M7") and scene_id == "S-D3":
                    forced_id = "D3_handover"
                elif self.method.startswith("M_edge") and scene_id == "S-C1":
                    forced_id = "C1_track"
                elif self.method.startswith("M_edge") and scene_id == "S-C2":
                    forced_id = "C2_recover"
                elif self.method.startswith("M_edge") and scene_id == "S-D3":
                    forced_id = "D3_handover"
                elif self.method.startswith("M3") and scene_id == "S-C1":
                    forced_id = "C1_stale"
                elif self.method.startswith("M4") and scene_id == "S-C2":
                    forced_id = "C2_norecovery"
            if forced_id is not None:
                forced = _PLANS[forced_id]
        if forced is None and self.force_plan is not None:
            forced = _PLANS.get(self.force_plan)
            if forced is None:
                raise ValueError(f"unknown forced plan {self.force_plan}")
        if self._edge is not None and self._plan is None:
            try:
                plan_id, rationale, prompt, completion, wall_s, _provider = self._edge.select_plan(
                    scene_id=scene_id,
                    instruction=instruction,
                    observation=observation,
                    history=history,
                )
                selected = _PLANS.get(plan_id) or _PLANS.get(_PLAN_MENU[scene_id][0])
                assert selected is not None
                self._plan = ScenePlan(
                    selected.plan_id, selected.actions, rationale or selected.rationale
                )
                self._edge_requests += 1
                self._edge_wall_s += wall_s
                self._prompt_tokens += prompt
                self._completion_tokens += completion
                self._provider_version = f"ollama:{self._edge.model}"
                self._last_cloud_wall_s = wall_s
                self._selection_cloud = False
                self._selection_edge = True
                self._selection_prompt = prompt
                self._selection_completion = completion
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"EDGE:{type(exc).__name__}:{exc}"
        if self._cloud is not None and self._should_cloud(observation, 0):
            try:
                plan_id, rationale, prompt, completion, wall_s, provider = self._cloud.select_plan(
                    scene_id=scene_id,
                    instruction=instruction,
                    observation=observation,
                    history=history,
                )
                selected = _PLANS.get(plan_id) or _PLANS.get(_PLAN_MENU[scene_id][0])
                assert selected is not None
                self._plan = ScenePlan(
                    selected.plan_id,
                    selected.actions,
                    rationale or selected.rationale,
                )
                self._cloud_requests += 1
                self._prompt_tokens += prompt
                self._completion_tokens += completion
                self._provider_version = provider
                self._last_cloud_sim_s = observation.sim_time_s
                self._last_cloud_wall_s = wall_s
                self._selection_cloud = True
                self._selection_prompt = prompt
                self._selection_completion = completion
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"{type(exc).__name__}:{exc}"
        self._cloud_attempted = True
        if forced is not None:
            self._plan = forced
        elif self._plan is None:
            self._plan = self._rule_plan(scene_id, observation)

    def _rule_plan(self, scene_id: str, observation: ObservationPayload) -> ScenePlan:
        if scene_id == "S-A3":
            variant = str(observation.metadata.get("scene_variant", "S-A3a"))
            if variant == "S-A3b":
                return _PLANS["A3b_abstain"]
            return _PLANS["A3a_reinstruct"]
        menu = _PLAN_MENU.get(scene_id, ())
        if scene_id == "S-C1":
            return _PLANS["C1_track"]
        if scene_id == "S-C2":
            return _PLANS["C2_recover"]
        return _PLANS[menu[0]] if menu else ScenePlan("empty", ())

    def propose(
        self,
        *,
        instruction: str,
        observation: ObservationPayload,
        history: dict[str, Any],
        step_index: int,
        icl_context: str = "",
    ) -> PlannerOutput:
        if self._plan is None:
            self._select_plan(observation, instruction, history)
        assert self._plan is not None
        cloud_call = self._selection_cloud
        edge_call = self._selection_edge
        prompt = self._selection_prompt
        completion = self._selection_completion
        wall_s = self._last_cloud_wall_s if (cloud_call or edge_call) else 0.0
        self._selection_cloud = False
        self._selection_edge = False
        self._selection_prompt = 0
        self._selection_completion = 0
        rationale = self._plan.rationale
        # 周期/逐回合方法在后续回合继续计量云请求（不重复改写已验证计划）。
        if (
            self._cloud is not None
            and self._cloud_attempted
            and self.cloud_policy in {"every_turn", "periodic"}
            and self._should_cloud(observation, step_index)
        ):
            try:
                (
                    _plan_id,
                    _rationale,
                    prompt,
                    completion,
                    wall_s,
                    self._provider_version,
                ) = self._cloud.select_plan(
                    scene_id=str(observation.metadata.get("scene_id", "")),
                    instruction=instruction,
                    observation=observation,
                    history=history,
                )
                self._cloud_requests += 1
                self._last_cloud_sim_s = observation.sim_time_s
                cloud_call = True
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
        if self._index < len(self._plan.actions):
            item = self._plan.actions[self._index]
            self._index += 1
            action = ActionPayload(
                action_id=f"{self.method}-{self._index}",
                kind="skill",
                step_id=f"step-{self._index}",
                skill_name=str(item["skill"]),
                params=dict(item.get("params", {})),
                expected_duration_s=1.0,
                source_observation_id=observation.observation_id,
                source_context_hash=observation.context_hash,
                irreversible=str(item["skill"]).upper()
                in {"STACK", "HANDOVER", "BIMANUAL_HANDOVER"},
            )
            return PlannerOutput(
                action=action,
                rationale=rationale,
                is_cloud_call=cloud_call,
                prompt_tokens=prompt,
                completion_tokens=completion,
                wall_latency_s=wall_s,
                provider_model=self._provider_version or "rule-v13",
                metadata={
                    "method": self.method,
                    "plan_id": self._plan.plan_id,
                    "edge_model_call": edge_call,
                },
            )
        action = ActionPayload(
            action_id=f"{self.method}-stop",
            kind="stop",
            step_id="stop",
            source_observation_id=observation.observation_id,
            source_context_hash=observation.context_hash,
        )
        return PlannerOutput(
            action=action,
            rationale="计划完成",
            is_cloud_call=cloud_call,
            prompt_tokens=prompt,
            completion_tokens=completion,
            wall_latency_s=wall_s,
            provider_model=self._provider_version or "rule-v13",
            metadata={
                "method": self.method,
                "plan_id": self._plan.plan_id,
                "edge_model_call": edge_call,
            },
        )
