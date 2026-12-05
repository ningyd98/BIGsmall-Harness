from __future__ import annotations

import base64
import io
import json
from typing import Any

import pytest
from PIL import Image

from bigsmall_harness.app.planner import (
    NaturalLanguageDAGPlanner,
    PlanValidationError,
    _extract_json_payload,
)
from bigsmall_harness.models.gateway import ModelResponse, ModelUnavailableError
from bigsmall_harness.perception.models import EntityState, WorldState
from bigsmall_harness.schemas.models import CameraFramePayload, ObservationPayload
from bigsmall_harness.skills import SkillSpec


def _world(**predicates: bool) -> WorldState:
    return WorldState(
        state_id="world",
        clock_domain="SIM_TIME_V1",
        timestamp_s=1,
        observation_id="frame",
        predicates=predicates,
    )


def _step(
    step_id: str = "scan",
    skill_name: str = "scan_workspace",
    *depends_on: str,
    **inputs: Any,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "skill_name": skill_name,
        "inputs": inputs,
        "depends_on": depends_on,
    }


def _plan(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"reasoning_summary": "按依赖顺序安排所需技能。", "steps": steps}


def _response(payload: dict[str, Any] | str) -> ModelResponse:
    return ModelResponse(
        payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False),
        tier="edge",
        latency_ms=8.5,
        tokens=40,
        model="test-model",
    )


_SCAN = SkillSpec(
    "scan_workspace",
    description="刷新工作台在线观测",
    input_schema={"type": "object", "additionalProperties": False},
    preconditions=("estop_clear",),
    postconditions=("workspace_observed",),
)
_LOCATE = SkillSpec(
    "locate_object",
    description="定位在线目标",
    preconditions=("workspace_observed",),
    postconditions=("target_localized",),
)
_PICK_PLACE_SKILLS = (
    _SCAN,
    _LOCATE,
    SkillSpec(
        "approach_grasp",
        description="对准目标",
        preconditions=("target_localized", "hand_empty"),
        postconditions=("grasp_aligned",),
    ),
    SkillSpec(
        "grasp",
        description="抓起已对准的物体",
        preconditions=("grasp_aligned", "target_localized", "hand_empty"),
        postconditions=("holding_object",),
    ),
    SkillSpec(
        "transport_and_place",
        description="放到目标区",
        preconditions=("holding_object", "goal_localized"),
        postconditions=("object_at_goal", "hand_empty", "gripper_open"),
    ),
)


def test_extract_json_ignores_nested_thoughts_fences_and_surrounding_prose() -> None:
    text = json.dumps(_plan(_step()), ensure_ascii=False)
    result = _extract_json_payload(
        f"<THINK>{text}\n<think>内部草稿</think>仍在草稿</tHiNk>\n"
        f"根据当前观察，任务如下。\n```json\n{text}\n```\n请检查计划。"
    )
    assert result["steps"][0]["skill_name"] == "scan_workspace"
    assert _extract_json_payload(f"[说明] 任务如下\n{text}\n已结束。") == result
    assert _extract_json_payload(f"```sh\necho '{text}'\n```\n计划如下\n{text}") == result
    assert _extract_json_payload(f"```\n{text}\n```") == result


def test_extract_strips_thinking_with_an_unmatched_quote_and_preserves_json_text() -> None:
    text = json.dumps(_plan(_step(label="<think>字面内容</think>")), ensure_ascii=False)
    result = _extract_json_payload(f'<think>包含孤立的 " 引号</think> {text}')
    assert result["steps"][0]["inputs"]["label"] == "<think>字面内容</think>"


@pytest.mark.parametrize(
    ("wrap", "reason"),
    [
        (lambda text: f"<think>草稿 {text}", "思考段未闭合"),
        (lambda text: f"[{text}]", "JSON 对象"),
        (lambda text: f'{{"草稿": 非法 {text}}}', "JSON 格式"),
        (lambda text: f"{text}\n{text}", "多个 JSON"),
        (lambda text: f"{text}\n```json\n{text}\n```", "多个 JSON"),
        (lambda text: f'{{"steps":[],{text[1:]}', "重复字段"),
    ],
)
def test_extract_rejects_ambiguous_malformed_and_nonobject_payloads(wrap, reason) -> None:
    with pytest.raises(PlanValidationError, match=reason):
        _extract_json_payload(wrap(json.dumps(_plan(_step()))))


def test_extract_rejects_oversized_model_output_before_looking_for_a_plan() -> None:
    text = json.dumps(_plan(_step()))
    with pytest.raises(PlanValidationError, match="模型回复.*长度上限"):
        _extract_json_payload(f"{'a' * 131_072}\n{text}")


def test_planner_sends_only_online_context_and_uses_a_topological_order() -> None:
    planner = NaturalLanguageDAGPlanner(_PICK_PLACE_SKILLS)
    instruction = "先环顾桌子并确认方块位置，再把它放到绿框里。"
    world = _world(
        estop_clear=True,
        estop_engaged=False,
        workspace_observed=True,
        target_localized=False,
        hand_empty=True,
        holding_object=False,
        goal_localized=True,
        fault_active=True,
    ).model_copy(
        update={
            "proprio": {"fault_state": "private-value", "tcp_pose": [0.0] * 6},
            "entities": {
                "target": EntityState(
                    entity_id="target",
                    label="目标方块",
                    position_m=(0.2, 0.1, 0.03),
                    confidence=0.9,
                    source_camera="overhead_rgbd",
                    observed_at_s=1,
                )
            },
        }
    )
    payload = _plan(
        _step("s5", "transport_and_place", "s4"),
        _step("s3", "approach_grasp", "s2"),
        _step("s2", "locate_object", "s1"),
        _step("s4", "grasp", "s3"),
        _step("s1"),
    )

    def request(messages: list[dict[str, Any]], image: dict[str, Any] | None) -> ModelResponse:
        assert image is None
        system, user = messages
        assert system["role"] == "system"
        assert "即使" in system["content"] and "五步" in system["content"]
        assert user["role"] == "user"
        assert "fault_active" not in user["content"]
        assert "private-value" not in user["content"]
        context = json.loads(user["content"])
        assert context["instruction"] == instruction
        assert context["icl_summary"] == {"package_id": "frozen-icl", "summary": "技能示例"}
        state = context["world_state"]
        assert state["entities"][0]["position_m"] == [0.2, 0.1, 0.03]
        assert state["holding_object"] is False and state["estop_engaged"] is False
        assert state["predicates"]["workspace_observed"] is True
        skill = context["skills"][0]
        assert skill["description"] == "刷新工作台在线观测"
        assert skill["input_schema"]["additionalProperties"] is False
        assert skill["preconditions"] == ["estop_clear"]
        assert skill["postconditions"] == ["workspace_observed"]
        return _response(payload)

    result = planner.plan(
        instruction,
        world,
        request,
        icl_summary={"package_id": "frozen-icl", "summary": "技能示例"},
    )
    assert [step.step_id for step in result.steps] == ["s1", "s2", "s3", "s4", "s5"]
    assert result.reasoning_summary == payload["reasoning_summary"]
    assert result.repair_attempts == 0


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (_plan(), "1 到 32 步"),
        (_plan(*(_step(str(i)) for i in range(33))), "1 到 32 步"),
        (_plan(_step(skill_name="sneak")), "未启用的技能.*sneak"),
        (_plan(_step(), _step()), "步骤标识.*重复"),
        (_plan(_step("s1", "scan_workspace", "s2")), "依赖.*不存在"),
        (
            _plan(_step("s1", "scan_workspace", "s2"), _step("s2", "scan_workspace", "s1")),
            "循环依赖",
        ),
        (_plan(_step("locate", "locate_object")), "前置条件.*workspace_observed"),
        (
            _plan(_step(), _step("locate", "locate_object")),
            "前置条件.*workspace_observed",
        ),
        (_plan(_step(extra_argument=True)), "未声明的字段"),
        (_plan({**_step(), "tool_calls": []}), "不允许的字段.*tool_calls"),
        ({**_plan(_step()), "tools": []}, "不允许的字段.*tools"),
        (_plan({**_step(), "depends_on": "scan"}), "depends_on.*数组"),
        (_plan({**_step(), "step_id": 1}), "step_id.*字符串"),
        (_plan({**_step(), "step_id": " "}), "step_id.*非空"),
        (_plan({"step_id": "s1", "skill_name": "scan_workspace"}), "inputs.*必填"),
        (
            {**_plan(_step()), "reasoning_summary": "<think>草稿</think>先观察。"},
            "规划说明.*思考段",
        ),
        ({**_plan(_step()), "reasoning_summary": "Scan the workspace."}, "规划说明.*中文"),
        ({**_plan(_step()), "reasoning_summary": "观" * 241}, "规划说明.*240"),
    ],
)
def test_rejects_invalid_structure_allowlist_and_unsatisfied_dags(payload, reason) -> None:
    planner = NaturalLanguageDAGPlanner((_SCAN, _LOCATE), max_repair_attempts=0)
    with pytest.raises(PlanValidationError, match=reason):
        planner.plan("观察工作台", _world(estop_clear=True), lambda *_: _response(payload))


@pytest.mark.parametrize(
    ("steps", "unsatisfied"),
    [
        (
            (_step("抓取", "grasp"), _step("再次抓取", "grasp", "抓取")),
            "再次抓取.*前置条件.*hand_empty",
        ),
        (
            (
                _step("抓取", "grasp"),
                _step("放置", "transport_and_place", "抓取"),
                _step("再次放置", "transport_and_place", "放置"),
            ),
            "再次放置.*前置条件.*holding_object",
        ),
    ],
)
def test_replays_ancestor_effects_that_clear_mutually_exclusive_predicates(
    steps: tuple[dict[str, Any], ...], unsatisfied: str
) -> None:
    planner = NaturalLanguageDAGPlanner(_PICK_PLACE_SKILLS, max_repair_attempts=0)
    world = _world(grasp_aligned=True, target_localized=True, hand_empty=True, goal_localized=True)
    with pytest.raises(PlanValidationError, match=unsatisfied):
        planner.plan("抓放方块", world, lambda *_: _response(_plan(*steps)))


@pytest.mark.parametrize(
    ("current", "changed"), [("gripper_open", "gripper_closed"), ("estop_clear", "estop_engaged")]
)
def test_does_not_carry_mutually_exclusive_effects_across_unrelated_steps(
    current: str, changed: str
) -> None:
    planner = NaturalLanguageDAGPlanner(
        (
            SkillSpec("change", postconditions=(changed,)),
            SkillSpec("check", preconditions=(current,)),
        ),
        max_repair_attempts=0,
    )
    world = _world(**{current: True, changed: False})
    unrelated = _plan(_step("s1", "change"), _step("s2", "check"))
    assert len(planner.plan("规划两个独立技能", world, lambda *_: _response(unrelated)).steps) == 2
    dependent = _plan(_step("s1", "change"), _step("s2", "check", "s1"))
    with pytest.raises(PlanValidationError, match=f"前置条件.*{current}"):
        planner.plan("先改变状态再检查", world, lambda *_: _response(dependent))


def test_validate_full_json_schema_preserving_local_references() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {"coordinates": {"$ref": "#/$defs/position"}},
        "$defs": {
            "position": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {"type": "number", "minimum": 0},
            }
        },
        "required": ["coordinates"],
        "additionalProperties": False,
    }
    planner = NaturalLanguageDAGPlanner(
        (SkillSpec("move", input_schema=schema),), max_repair_attempts=0
    )

    def move(coordinates: list[float]) -> ModelResponse:
        return _response(_plan(_step("m", "move", coordinates=coordinates)))

    for coordinates, reason in (([0.1, 0.2], "minItems"), ([0.1, 0.2, -0.3], "minimum")):
        with pytest.raises(PlanValidationError, match=f"coordinates.*{reason}"):
            planner.plan("测试定位参数", _world(), lambda *_, values=coordinates: move(values))
    result = planner.plan("测试定位参数", _world(), lambda *_: move([0.1, 0.2, 0.3]))
    assert result.steps[0].inputs == {"coordinates": [0.1, 0.2, 0.3]}


def test_never_retrieves_external_json_schema_references(monkeypatch) -> None:
    def network_request(*_args, **_kwargs) -> None:
        pytest.fail("JSON Schema validation attempted a network request")

    monkeypatch.setattr("urllib.request.urlopen", network_request)
    planner = NaturalLanguageDAGPlanner(
        (SkillSpec("test", input_schema={"$ref": "https://remote.invalid/schema"}),),
        max_repair_attempts=0,
    )
    with pytest.raises(PlanValidationError, match="输入模式.*不可解析的引用"):
        planner.plan("测试输入模式", _world(), lambda *_: _response(_plan(_step("s", "test"))))


def test_empty_json_schema_preserves_unconstrained_skill_inputs() -> None:
    planner = NaturalLanguageDAGPlanner((SkillSpec("custom"),))
    payload = _plan(_step("s1", "custom", label="方块"))
    result = planner.plan("调用自定义技能", _world(), lambda *_: _response(payload))
    assert result.steps[0].inputs == {"label": "方块"}


def test_legacy_arrays_require_opt_in_and_use_the_same_plan_validation() -> None:
    legacy = NaturalLanguageDAGPlanner((_SCAN, _LOCATE), allow_legacy_array=True)
    text = '[{"step_id":"s1","skill_name":"scan_workspace"}]'
    result = legacy.plan(
        "查看工作台", _world(estop_clear=True), lambda *_: _response(f"```json\n{text}\n```")
    )
    assert result.steps[0].inputs == {}
    assert result.steps[0].depends_on == ()
    assert "技能" in result.reasoning_summary

    with pytest.raises(PlanValidationError, match="前置条件.*estop_clear"):
        legacy.plan("查看工作台", _world(estop_clear=False), lambda *_: _response(text))

    strict = NaturalLanguageDAGPlanner((_SCAN,), max_repair_attempts=0)
    with pytest.raises(PlanValidationError, match="JSON 对象"):
        strict.plan("查看工作台", _world(estop_clear=True), lambda *_: _response(text))


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e309"])
def test_rejects_nonfinite_input_numbers(number: str) -> None:
    source = json.dumps(_plan(_step(position="number-here"))).replace('"number-here"', number)
    with pytest.raises(PlanValidationError, match="非有限数值"):
        _extract_json_payload(source)


def test_repairs_twice_using_only_current_feedback_and_accounts_for_all_calls() -> None:
    planner = NaturalLanguageDAGPlanner((_SCAN, _LOCATE))
    invalid = _response(_plan(_step("s", "unknown_skill")))
    responses = iter(
        (
            ModelResponse(
                f"<think>secret reasoning</think>{invalid.text}", "cloud", 4, 18, "cloud-test"
            ),
            _response(_plan(_step("locate", "locate_object"))),
            _response(_plan(_step(), _step("locate", "locate_object", "scan"))),
        )
    )
    calls: list[tuple[str, ...]] = []

    def request(messages: list[dict[str, Any]], image: dict[str, Any] | None) -> ModelResponse:
        assert image is None
        calls.append(tuple(message["content"] for message in messages))
        messages.append({"role": "assistant", "content": "do not retain test mutation"})
        return next(responses)

    result = planner.plan("先环顾工作台再定位", _world(estop_clear=True), request)
    assert tuple(map(len, calls)) == (2, 3, 3)
    assert calls[0] == calls[1][:2] == calls[2][:2]
    assert "secret reasoning" not in str(calls)
    assert "未启用的技能" in calls[1][2]
    assert "前置条件" in calls[2][2]
    assert (result.model_name, result.tier, result.repair_attempts) == ("test-model", "edge", 2)
    assert result.latency_ms == 21
    assert result.tokens == 98


def test_reports_last_validation_error_when_repairs_are_exhausted() -> None:
    planner = NaturalLanguageDAGPlanner((_SCAN, _LOCATE))
    responses = iter((_response("无效"), _response(_plan()), _response(_plan(_step()))))
    with pytest.raises(PlanValidationError, match="前置条件.*estop_clear") as error:
        planner.plan("环顾工作台", _world(estop_clear=False), lambda *_: next(responses))
    assert error.value.repair_attempts == 2
    assert next(responses, None) is None


def test_model_unavailable_is_reported_to_the_caller_without_repair() -> None:
    planner = NaturalLanguageDAGPlanner((_SCAN,))
    outage = ModelUnavailableError("模型不可用")
    calls = 0

    def request(*_args: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        raise outage

    with pytest.raises(ModelUnavailableError) as error:
        planner.plan("观察工作台", _world(estop_clear=True), request)
    assert error.value is outage
    assert calls == 1


def test_attaches_compressed_rgb_from_observation_as_separate_content_part() -> None:
    raw = io.BytesIO()
    Image.new("RGB", (960, 720), color="lime").save(raw, format="PNG")
    frame = CameraFramePayload(
        camera_id="overhead_rgbd",
        width=960,
        height=720,
        rgb_png_base64=base64.b64encode(raw.getvalue()).decode("ascii"),
        depth_float32_base64="private-depth-data",
    )
    observation = ObservationPayload(
        observation_id="frame",
        episode_id="episode",
        step_index=0,
        sim_time_s=0,
        wall_time_s=0,
        context_hash="frame-hash",
        cameras=(frame.model_copy(update={"rgb_png_base64": "corrupt"}), frame),
        metadata={"fault_diagnostic": "private-observation-metadata"},
    )
    planner = NaturalLanguageDAGPlanner((_SCAN,))

    def request(messages: list[dict[str, Any]], image: dict[str, Any] | None) -> ModelResponse:
        assert "private-" not in str(messages)
        assert "base64" not in str(messages)
        assert image is not None and image["type"] == "image_url"
        header, data = image["image_url"]["url"].split(",", maxsplit=1)
        assert header == "data:image/jpeg;base64"
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as compressed:
            assert compressed.width <= 512 and compressed.height <= 512
            assert compressed.width * 3 == compressed.height * 4
        return _response(_plan(_step()))

    result = planner.plan(
        "看一下工作台", _world(estop_clear=True), request, observation=observation
    )
    assert result.steps[0].skill_name == "scan_workspace"
