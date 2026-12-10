"""Everyday visual planning validates model output and separates edge and cloud usage."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import pytest
from PIL import Image

from bigsmall_harness.runtime.generalized_planner import MethodScenePlanner
from bigsmall_harness.runtime.planners import PlannerOutput
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload


def _rgb_observation(
    scene_id: str, *, variant: str = "", has_rgb: bool = True
) -> ObservationPayload:
    image = Image.new("RGB", (16, 16), (20, 140, 180))
    image.paste((225, 70, 50), (6, 6, 16, 16))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    rgb = base64.b64encode(buffer.getvalue()).decode("ascii") if has_rgb else None
    return ObservationPayload(
        observation_id="observed",
        episode_id="visual",
        step_index=0,
        sim_time_s=0.0,
        wall_time_s=0.0,
        context_hash="context",
        cameras=(
            CameraFramePayload(camera_id="overhead_rgbd", width=16, height=16, rgb_png_base64=rgb),
            CameraFramePayload(camera_id="wrist_rgb", width=16, height=16),
        ),
        metadata={
            "scene_id": scene_id,
            "scene_family": "dual_arm" if scene_id.endswith("b") else "single_arm",
            "scene_variant": variant,
            "everyday_visual": {"confidence": 0.92, "free_socket_id": "slot_b"},
        },
    )


def _response(
    url: str, plan: list[dict[str, Any]], *, prompt_tokens: int = 17, completion_tokens: int = 8
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "inference-fixture",
            "choices": [{"message": {"content": json.dumps({"steps": plan})}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        },
        request=httpx.Request("POST", url),
    )


def _step(skill: str, **params: Any) -> dict[str, Any]:
    return {"skill": skill, "params": params}


def _propose(
    planner: MethodScenePlanner, observation: ObservationPayload, *completed: str
) -> PlannerOutput:
    return planner.propose(
        instruction="翻开笔记本到 105 度，随后合上",
        observation=observation,
        history={"completed_steps": [{"skill": skill} for skill in completed]},
        step_index=len(completed),
    )


def test_local_full_plan_sends_rgb_and_preserves_optional_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict[str, Any]] = []
    steps = [
        _step("STABILIZE_BASE"),
        _step("APPROACH_LIP"),
        _step("HINGE_OPEN_ARC", target_angle_deg=105),
        _step("HINGE_CLOSE_ARC"),
        _step("RELEASE_STABILIZE"),
    ]

    def post(url: str, **kwargs: Any) -> httpx.Response:
        requests.append(kwargs["json"])
        return _response(url, steps)

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    observation = _rgb_observation("S-F1b", variant="laptop_open_close")
    completed: list[str] = []
    for model_step in steps:
        output = _propose(planner, observation, *completed)
        assert output.action.skill_name == model_step["skill"]
        assert output.action.params == model_step["params"]
        assert output.action.source_observation_id == observation.observation_id
        assert output.metadata["images_sent_count"] == (0 if completed else 1)
        completed.append(model_step["skill"])
    assert _propose(planner, observation, *completed).action.kind == "stop"
    assert planner.edge_requests == len(requests) == 1
    assert planner.cloud_requests == 0
    content = requests[0]["messages"][1]["content"]
    prompt = json.loads(content[0]["text"])
    assert prompt["ordered_remaining_skills"] == completed
    assert "HINGE_CLOSE_ARC" in prompt["available_skills"]
    assert prompt["mode"] == "full_plan"
    assert "response_example" not in prompt
    images = [item["image_url"]["url"] for item in content if item["type"] == "image_url"]
    assert len(images) == 1
    encoded = images[0].removeprefix("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        assert image.format == "JPEG"
        assert image.convert("RGB").getextrema()[0][0] != image.convert("RGB").getextrema()[0][1]


@pytest.mark.parametrize(
    ("scene", "steps"),
    [
        ("S-F1", [_step("OPEN_LAPTOP_ALL")]),
        ("S-F1", [_step("HINGE_OPEN_ARC", target_angle_deg=105), _step("APPROACH_LIP")]),
        ("S-F1", [_step("APPROACH_LIP"), _step("HINGE_OPEN_ARC")]),
        ("S-F1", [_step("APPROACH_LIP"), _step("HINGE_OPEN_ARC", target_angle_deg=True)]),
        ("S-F1", [_step("APPROACH_LIP")]),
        (
            "S-F3",
            [
                _step("PICK_PLUG"),
                _step("PRE_ALIGN_SOCKET", slot="other"),
                _step("INSERT_PLUG_COMPLIANT"),
            ],
        ),
    ],
)
def test_invalid_everyday_plan_stops_and_accounts_both_local_attempts(
    monkeypatch: pytest.MonkeyPatch, scene: str, steps: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: _response(url, steps))
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")

    output = _propose(planner, _rgb_observation(scene))

    assert output.action.kind == "stop"
    assert output.metadata["planner_failed"] is True
    assert output.metadata["parse_error_count"] == 2
    assert output.metadata["edge_model_call"] is True
    assert output.metadata["images_sent_count"] == 2
    assert planner.edge_requests == 2
    assert planner.cloud_requests == planner.cloud_prompt_tokens == 0


@pytest.mark.parametrize(
    ("scene", "skill", "instruction"),
    [
        ("S-F2", "GRASP_HANDLE", "握住水壶的绿色把手，将液珠倒入青色杯内。"),
        ("S-F3", "PICK_PLUG", "拿起插头，将其插入空闲插槽。"),
        ("S-F1b", "STABILIZE_BASE", "稳定底座，将笔记本盖板翻开到约 105 度。"),
        ("S-F2b", "STABILIZE_BASE", "稳定底座，将水壶液珠倒入青色杯内。"),
        ("S-F3b", "STABILIZE_BASE", "稳定底座，将插头插入空闲插槽。"),
    ],
)
def test_everyday_next_only_shows_exact_reply_for_parameterless_skill(
    monkeypatch: pytest.MonkeyPatch, scene: str, skill: str, instruction: str
) -> None:
    step = _step(skill)
    requests: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        requests.append(kwargs["json"])
        return _response(url, [step])

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(
        method="local-synchronous",
        use_cloud=False,
        cloud_policy="every_turn",
        edge_backend="ollama",
    )
    output = planner.propose(
        instruction=instruction,
        observation=_rgb_observation(scene),
        history={"completed_steps": []},
        step_index=0,
    )
    assert output.action.skill_name == skill and output.action.params == {}
    assert planner.edge_requests == len(requests) == 1
    assert planner.cloud_requests == 0
    content = requests[0]["messages"][1]["content"]
    prompt = json.loads(content[0]["text"])
    assert prompt["mode"] == "next_action_only"
    assert prompt["ordered_remaining_skills"] == [skill]
    assert prompt.get("response_example") == {"steps": [step]}
    assert 'Keep "params" as the empty object {}' in prompt["rule"]
    assert "The skill resolves the target geometry" in prompt["rule"]
    assert "marker IDs" in prompt["rule"]
    assert "Do not include arm, coordinates, or any extra fields" in prompt["rule"]
    assert "opening angle" not in prompt["rule"]
    assert "free slot" not in prompt["rule"]
    assert content[1]["type"] == "image_url"


def test_every_turn_cloud_plan_is_strictly_next_only_even_on_first_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bigsmall_harness.runtime.generalized_planner._paid_call_allowed",
        lambda _scene_id: True,
    )
    prompts: list[dict[str, Any]] = []
    answers = iter([_step("PICK_PLUG"), _step("PRE_ALIGN_SOCKET", slot="slot_b")])

    def post(url: str, **kwargs: Any) -> httpx.Response:
        text = kwargs["json"]["messages"][1]["content"][0]["text"]
        prompts.append(json.loads(text))
        return _response(url, [next(answers)])

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(
        method="supervised",
        use_cloud=True,
        cloud_policy="every_turn",
        max_cloud_calls_per_episode=12,
    )
    observation = _rgb_observation("S-F3")
    first = _propose(planner, observation)
    second = _propose(planner, observation, "PICK_PLUG")
    assert first.action.skill_name == "PICK_PLUG"
    assert second.action.skill_name == "PRE_ALIGN_SOCKET"
    assert second.action.params == {"slot": "slot_b"}
    assert planner.cloud_requests == 2
    assert all(prompt["mode"] == "next_action_only" for prompt in prompts)
    assert prompts[0]["ordered_remaining_skills"] == ["PICK_PLUG"]
    assert prompts[1]["ordered_remaining_skills"] == ["PRE_ALIGN_SOCKET"]
    assert 'The only "params" key is "slot"' in prompts[1]["rule"]
    assert all(slot in prompts[1]["rule"] for slot in ("slot_a", "slot_b"))
    assert "opening angle" not in prompts[1]["rule"]


def test_adaptive_paid_cap_counts_invalid_attempt_and_prevents_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bigsmall_harness.runtime.generalized_planner._paid_call_allowed",
        lambda _scene_id: True,
    )
    requests: list[str] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        requests.append(url)
        return _response(url, [_step("OPEN_LAPTOP_ALL")])

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(
        method="adaptive", use_cloud=True, adaptive_router=True, max_cloud_calls_per_episode=12
    )
    observation = _rgb_observation("S-F1")
    first = _propose(planner, observation)
    planner.request_replan("invalid")
    second = _propose(planner, observation)
    assert first.action.kind == second.action.kind == "stop"
    assert first.is_cloud_call is True
    assert second.is_cloud_call is False
    assert planner.cloud_requests == len(requests) == 1
    assert planner.cloud_prompt_tokens == 17
    assert planner.cloud_completion_tokens == 8


def test_adaptive_edge_rejection_does_not_count_as_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bigsmall_harness.runtime.generalized_planner._paid_call_allowed",
        lambda _scene_id: True,
    )
    requests: list[str] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        requests.append(url)
        return _response(url, [_step("POUR_ALL")])

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(
        method="adaptive",
        use_cloud=True,
        adaptive_router=True,
        edge_backend="ollama",
        cloud_base_url="https://unused.invalid/v1",
        edge_base_url="http://127.0.0.1:11434/v1",
    )
    output = _propose(planner, _rgb_observation("S-F2b"))
    assert output.action.kind == "stop"
    assert output.metadata["edge_model_call"] is True
    assert output.is_cloud_call is False
    assert len(requests) == 2 and all(url.startswith("http://127.0.0.1") for url in requests)
    assert planner.cloud_requests == planner.cloud_prompt_tokens == 0
    assert planner.edge_requests == 2


def test_adaptive_escalation_retains_both_provider_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bigsmall_harness.runtime.generalized_planner._paid_call_allowed",
        lambda _scene_id: True,
    )

    def post(url: str, **kwargs: Any) -> httpx.Response:
        if url.startswith("http://127.0.0.1"):
            return _response(url, [_step("OPEN_LAPTOP_ALL")], prompt_tokens=21)
        return _response(
            url,
            [_step("APPROACH_LIP"), _step("HINGE_OPEN_ARC", target_angle_deg=105)],
            prompt_tokens=34,
        )

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(
        method="adaptive",
        use_cloud=True,
        adaptive_router=True,
        edge_backend="ollama",
        cloud_base_url="https://unused.invalid/v1",
    )
    output = _propose(planner, _rgb_observation("S-F1"))
    assert output.action.skill_name == "APPROACH_LIP"
    assert output.metadata["edge_model_calls"] == planner.edge_requests == 2
    assert output.metadata["cloud_model_calls"] == planner.cloud_requests == 1
    assert output.metadata["images_sent_count"] == 3
    assert output.prompt_tokens == planner.prompt_tokens == 76
    assert planner.cloud_prompt_tokens == 34


def test_everyday_cloud_is_disabled_until_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BIGSMALL_VLM_ALLOW_PAID_CALL", raising=False)

    def unexpected_http(*args: Any, **kwargs: Any) -> httpx.Response:
        pytest.fail("cloud HTTP request without opt-in")

    monkeypatch.setattr(httpx, "post", unexpected_http)
    planner = MethodScenePlanner(method="world", use_cloud=True)
    output = _propose(planner, _rgb_observation("S-F1"))
    assert output.action.kind == "stop"
    assert output.metadata["planner_failed"] is True
    assert planner.cloud_requests == 0


def test_everyday_vision_requires_at_least_one_actual_rgb_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_http(*args: Any, **kwargs: Any) -> httpx.Response:
        pytest.fail("attempted VLM request without an RGB image")

    monkeypatch.setattr(httpx, "post", unexpected_http)
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    output = _propose(planner, _rgb_observation("S-F1", has_rgb=False))
    assert output.action.kind == "stop"
    assert output.metadata["images_sent_count"] == planner.edge_requests == 0


_POUR_INSTRUCTION = "握住水壶的绿色把手，将蓝色液珠倒入青色杯内，随后把水壶放回桌面。"


def _pour_observation(*, color: str = "cyan", visible: bool = True) -> ObservationPayload:
    observation = _rgb_observation("S-F2")
    return observation.model_copy(
        update={
            "metadata": {
                **observation.metadata,
                "everyday_visual": {
                    "target_cup_color": color,
                    "target_cup_mouth_m": (0.58, -0.04, 0.09) if visible else None,
                },
            },
        },
    )


def _pour_proposal(
    planner: MethodScenePlanner,
    observation: ObservationPayload,
    *completed: str,
    instruction: str = _POUR_INSTRUCTION,
) -> PlannerOutput:
    return planner.propose(
        instruction=instruction,
        observation=observation,
        history={"completed_steps": [{"skill": skill} for skill in completed]},
        step_index=len(completed),
    )


def _pour_model_steps(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _step("GRASP_HANDLE"),
        _step("ALIGN_SPOUT", **params),
        _step("POUR_LIQUID"),
        _step("RETURN_VESSEL"),
    ]


@pytest.mark.parametrize(
    "params",
    [
        {"cup_color": "  TEAL_CUP  "},
        {"color": " Cyan Cup ", "target_color": "青色水杯"},
        {"target_cup": "The target cup"},
        {"target_color": " cyan ", "arm": "single"},
        {},
    ],
)
def test_pour_normalizes_safe_model_cup_aliases_against_task_and_visible_cup(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
) -> None:
    prompts: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        parts = kwargs["json"]["messages"][1]["content"]
        assert any(part["type"] == "image_url" for part in parts)
        prompts.append(json.loads(parts[0]["text"]))
        return _response(url, _pour_model_steps(params))

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    observation = _pour_observation()
    first = _pour_proposal(planner, observation)
    assert first.action.skill_name == "GRASP_HANDLE"
    assert first.metadata["parse_error_count"] == 0
    aligned = _pour_proposal(planner, observation, "GRASP_HANDLE")
    assert aligned.action.skill_name == "ALIGN_SPOUT"
    assert aligned.action.params == {
        **({"arm": "single"} if "arm" in params else {}),
        "target_color": "cyan",
    }
    assert len(prompts) == planner.edge_requests == 1
    assert {"skill": "ALIGN_SPOUT", "params": {"target_color": "cyan"}} in (
        prompts[0]["align_spout_examples"]
    )


@pytest.mark.parametrize(
    ("params", "observed_color", "visible", "instruction"),
    [
        ({"color": "yellow_cup"}, "cyan", True, _POUR_INSTRUCTION),
        ({"cup_color": "cyan", "color": "orange"}, "cyan", True, _POUR_INSTRUCTION),
        ({"color": "cyan", "arm": "left"}, "cyan", True, _POUR_INSTRUCTION),
        ({"color": "cyan", "disable_safety": True}, "cyan", True, _POUR_INSTRUCTION),
        ({"color": "cyan"}, "orange", True, _POUR_INSTRUCTION),
        ({"color": "cyan"}, "cyan", False, _POUR_INSTRUCTION),
        ({}, "cyan", True, "请把水倒进一个杯子。"),
        ({}, "cyan", True, "不要倒入青色杯。"),
    ],
)
def test_pour_rejects_unverified_or_unauthorized_cup_selection(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    observed_color: str,
    visible: bool,
    instruction: str,
) -> None:
    monkeypatch.setattr(
        httpx, "post", lambda url, **kwargs: _response(url, _pour_model_steps(params))
    )
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    proposal = _pour_proposal(
        planner, _pour_observation(color=observed_color, visible=visible), instruction=instruction
    )
    assert proposal.action.kind == "stop"
    assert proposal.metadata["planner_failed"] is True
    assert planner.edge_requests == 2 and planner.cloud_requests == 0


def test_cached_spout_alignment_requires_cup_in_current_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: _response(url, _pour_model_steps({})))
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    assert _pour_proposal(planner, _pour_observation()).action.skill_name == "GRASP_HANDLE"
    proposal = _pour_proposal(planner, _pour_observation(visible=False), "GRASP_HANDLE")
    assert proposal.action.kind == "stop"
    assert proposal.metadata["planner_failed"] is True
    assert planner.edge_requests == 1


def test_alignment_trace_evidence_omits_unrecognized_provider_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = {
        "color": "TEAL_CUP",
        "target_cup": "value-outside-receiving-cup-vocabulary",
        "unknown-provider-field": "opaque-provider-value",
    }

    def post(url: str, **kwargs: Any) -> httpx.Response:
        return _response(url, _pour_model_steps(params))

    monkeypatch.setattr(httpx, "post", post)
    planner = MethodScenePlanner(method="local", use_cloud=False, edge_backend="ollama")
    proposal = _pour_proposal(planner, _pour_observation())
    assert proposal.action.kind == "stop"
    evidence = proposal.metadata["alignment_argument_evidence"]
    assert (
        evidence
        == [
            {
                "origin": "edge_vlm",
                "color_fields": {"color": "cyan", "target_cup": None},
                "unexpected_fields": 1,
            }
        ]
        * 2
    )
