"""使用在线观测将用户指令编排为经过校验的技能 DAG。"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import chain
from typing import Annotated, Any, Never

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as InputValidationError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from bigsmall_harness.models.gateway import ModelResponse, ModelTier
from bigsmall_harness.perception.models import WorldState
from bigsmall_harness.schemas import ObservationPayload
from bigsmall_harness.skills import SkillSpec, SkillStep

_MAX_STEPS = 32
_MAX_REPAIR_ATTEMPTS = 2
_MAX_REPLY_LENGTH = 131_072
_MAX_SUMMARY_LENGTH = 240
_CAMERA_MAX_DIMENSION = 512
_ONLINE_PREDICATES = frozenset(
    {
        "workspace_observed",
        "target_visible",
        "target_localized",
        "goal_localized",
        "hand_empty",
        "holding_object",
        "gripper_open",
        "gripper_closed",
        "estop_clear",
        "estop_engaged",
        "object_at_goal",
        "object_placed",
        "table_localized",
    }
)
_OPPOSITE_PREDICATE = {
    "holding_object": "hand_empty",
    "hand_empty": "holding_object",
    "gripper_open": "gripper_closed",
    "gripper_closed": "gripper_open",
    "estop_clear": "estop_engaged",
    "estop_engaged": "estop_clear",
}
_PICK_AND_PLACE = (
    "scan_workspace",
    "locate_object",
    "approach_grasp",
    "grasp",
    "transport_and_place",
)
_SYSTEM_PROMPT = (
    "你是具身应用的任务规划器。根据用户指令、在线世界状态和技能目录编排任务。"
    "技能目录和在线数据用于规划，冻结知识包的摘要仅供参考。"
    "只输出一个 JSON 对象，顶层仅包含 reasoning_summary 和 steps。"
    f"reasoning_summary 用一句简洁中文说明步骤顺序，最多 {_MAX_SUMMARY_LENGTH} 字。"
    f"steps 包含 1 到 {_MAX_STEPS} 个步骤。"
    "每步有且仅有 step_id、skill_name、inputs、depends_on 四个字段。"
    "step_id 是唯一的非空字符串，skill_name 只可取技能目录中的 name。"
    "inputs 是符合该技能输入模式的 JSON 对象，无需参数时写 {}。"
    "depends_on 是先决步骤标识的数组，无依赖时写 []，所有依赖必须无环。"
    "每个前置条件须已在线确认成立，或由该步骤声明依赖的祖先技能的后置条件提供。"
    "持物与空手、夹爪打开与关闭、急停解除与触发是互斥状态，以最近的祖先效果为准。"
    "即使已有在线观测，也要保留用户明确要求的观察、刷新和定位步骤。"
    "按用户要求的次序声明依赖，仅安排完成任务所需的技能。"
    "定位与抓取无需传坐标；调用 transport_and_place 时按用户指定落点填 inputs："
    '绿框用 {} 或 {"anchor": "goal"}，桌子正中心用 {"anchor": "table_center"}，'
    "桌面其他方位用对应 anchor，相对偏移加 offset_xy_m([dx,dy]米，右+X上+Y)，"
    "也可传 place_target_m 或 image_uv；严禁忽略用户指定落点。"
    "仅查询/查看桌面时也必须输出至少 1 个观测步骤（如 scan_workspace），严禁输出空 steps。"
)
_THINK_PATTERN = r"</?think\s*>"
_THINK_TAG = re.compile(_THINK_PATTERN, re.IGNORECASE)
_THINK_OR_STRING = re.compile(
    r'(?<!\\)"(?:[^"\\\r\n]|\\[^\r\n])*+"|' + _THINK_PATTERN,
    re.IGNORECASE,
)
_HAN_CHARACTER = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_CODE_FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,})[ \t]*(?P<label>[^\r\n`]*)\r?\n"
    r"(?P<body>.*?)^[ \t]*(?P=fence)`*[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)

type _NonBlank = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
type _ModelRequest = Callable[[list[dict[str, Any]], dict[str, Any] | None], ModelResponse]


class PlanValidationError(ValueError):
    """模型未能给出通过校验的任务规划。"""

    def __init__(self, message: str, *, repair_attempts: int = 0) -> None:
        super().__init__(message)
        self.repair_attempts = repair_attempts


class _PlanStepPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    step_id: _NonBlank
    skill_name: _NonBlank
    inputs: dict[str, Any]
    depends_on: list[_NonBlank]


class MissionPlanPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reasoning_summary: _NonBlank
    steps: list[_PlanStepPayload] = Field(min_length=1, max_length=_MAX_STEPS)


@dataclass(frozen=True)
class NaturalLanguagePlan:
    steps: tuple[SkillStep, ...]
    reasoning_summary: str
    model_name: str
    tier: ModelTier
    latency_ms: float
    tokens: int
    repair_attempts: int


def _strip_thinking(text: str) -> str:
    parts: list[str] = []
    start = depth = position = 0
    while token := (_THINK_TAG if depth else _THINK_OR_STRING).search(text, position):
        position = token.end()
        value = token.group()
        if value.startswith('"'):
            continue
        if value.startswith("</"):
            if depth:
                depth -= 1
            else:
                parts.clear()
            if depth == 0:
                start = token.end()
        else:
            if depth == 0:
                parts.append(text[start : token.start()])
            depth += 1
    if depth:
        raise PlanValidationError("模型回复的思考段未闭合")
    parts.append(text[start:])
    return "".join(parts)


def _unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise PlanValidationError(f"JSON 对象包含重复字段 {key[:80]!r}")
        fields[key] = value
    return fields


def _reject_nonfinite(_: str) -> Never:
    raise PlanValidationError("JSON 对象包含非有限数值")


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        _reject_nonfinite(text)
    return value


_JSON_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_json_fields,
    parse_constant=_reject_nonfinite,
    parse_float=_finite_json_float,
)


def _decode_json(text: str) -> Any:
    try:
        return _JSON_DECODER.decode(text)
    except (json.JSONDecodeError, PlanValidationError):
        raise
    except (RecursionError, ValueError):
        raise PlanValidationError("JSON 内容的嵌套层级或数值超出可解析范围") from None


def _json_envelopes(text: str) -> Iterator[str]:
    """只识别顶层候选，避免从无效对象或数组内提取嵌套的任务。"""
    depth = 0
    quoted = escaped = False
    start = 0
    for index, character in enumerate(text):
        if depth == 0:
            if character in "{[":
                start = index
                depth = 1
        elif quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "{[":
            depth += 1
        elif character in "}]":
            depth -= 1
            if depth == 0:
                yield text[start : index + 1]
    if depth:
        yield text[start:]


def _extract_json_payload(text: str, *, allow_legacy_array: bool = False) -> dict[str, Any]:
    """提取模型回复中唯一的 JSON 对象。"""
    if len(text) > _MAX_REPLY_LENGTH:
        raise PlanValidationError(f"模型回复超过 {_MAX_REPLY_LENGTH} 字符的长度上限")
    text = _strip_thinking(text).strip().removeprefix("\ufeff").lstrip()
    try:
        payload = _decode_json(text)
    except json.JSONDecodeError as outer_error:
        fenced = (
            match.group("body").strip()
            for match in _CODE_FENCE.finditer(text)
            if match.group("label").strip().casefold() == "json"
            or (
                not match.group("label").strip()
                and match.group("body").lstrip().startswith(("{", "["))
            )
        )
        candidates = chain(fenced, _json_envelopes(_CODE_FENCE.sub("", text)))
        decoded: list[Any] = []
        problem = outer_error
        for candidate in candidates:
            try:
                decoded.append(_decode_json(candidate))
            except json.JSONDecodeError as error:
                problem = error
            if len(decoded) > 1:
                raise PlanValidationError(
                    "模型回复包含多个 JSON 候选，请只输出一个任务对象"
                ) from None
        if not decoded:
            raise PlanValidationError(
                f"模型回复的 JSON 格式无效（第 {problem.lineno} 行第 {problem.colno} 列）"
            ) from None
        payload = decoded[0]
    if allow_legacy_array and isinstance(payload, list):
        return {
            "reasoning_summary": "按模型给出的技能依赖安排任务。",
            "steps": [
                {"inputs": {}, "depends_on": [], **step} if isinstance(step, dict) else step
                for step in payload
            ],
        }
    if not isinstance(payload, dict):
        raise PlanValidationError("规划必须是一个 JSON 对象")
    return payload


def _parse_plan(text: str, *, allow_legacy_array: bool) -> MissionPlanPayload:
    try:
        payload = MissionPlanPayload.model_validate(
            _extract_json_payload(text, allow_legacy_array=allow_legacy_array)
        )
    except ValidationError as error:
        issue = error.errors(include_url=False, include_context=False, include_input=False)[0]
        field = ".".join(str(item) for item in issue["loc"])
        kind = issue["type"]
        if kind == "extra_forbidden":
            raise PlanValidationError(f"规划 JSON 包含不允许的字段 {field[:100]!r}") from None
        if field == "steps" and kind in ("too_short", "too_long"):
            raise PlanValidationError(f"任务必须包含 1 到 {_MAX_STEPS} 步") from None
        explanation = {
            "missing": "为必填字段",
            "string_type": "必须是字符串",
            "string_too_short": "必须是非空字符串",
            "string_pattern_mismatch": "必须是非空字符串",
            "dict_type": "必须是 JSON 对象",
            "model_type": "必须是 JSON 对象",
            "list_type": "必须是数组",
        }.get(kind, "不符合规划结构")
        raise PlanValidationError(f"规划 JSON 字段 {field[:100]!r} {explanation}") from None
    if _THINK_TAG.search(payload.reasoning_summary):
        raise PlanValidationError("规划说明包含思考段，请提供一句简洁中文说明")
    if len(payload.reasoning_summary.strip()) > _MAX_SUMMARY_LENGTH:
        raise PlanValidationError(f"规划说明最多 {_MAX_SUMMARY_LENGTH} 字")
    if not _HAN_CHARACTER.search(payload.reasoning_summary):
        raise PlanValidationError("规划说明必须包含中文")
    return payload


def _check_inputs(step: SkillStep, validator: Validator) -> None:
    try:
        issue = next(validator.iter_errors(step.inputs), None)
    except Unresolvable:
        raise PlanValidationError(
            f"技能 {step.skill_name!r} 的输入模式包含不可解析的引用"
        ) from None
    except RecursionError:
        raise PlanValidationError(
            f"技能 {step.skill_name!r} 的输入模式超出可解析的嵌套层级"
        ) from None
    if issue is not None:
        raise PlanValidationError(_describe_input_error(step, issue))


def _describe_input_error(step: SkillStep, error: InputValidationError) -> str:
    path = "inputs" + "".join(f"[{component!r}]" for component in error.absolute_path)
    expected, instance = error.validator_value, error.instance
    if error.validator == "required" and isinstance(expected, list) and isinstance(instance, dict):
        missing = [field for field in expected if field not in instance]
        detail = f"缺少必填字段 {', '.join(missing)}"
    elif error.validator in ("additionalProperties", "unevaluatedProperties"):
        detail = "包含输入模式未声明的字段"
    else:
        detail = f"不符合输入模式的 {error.validator} 约束"
    return f"步骤 {step.step_id[:80]!r} 的 {path[:120]} {detail}"


def _compress_online_frame(observation: ObservationPayload | None) -> dict[str, Any] | None:
    if observation is None:
        return None
    for camera in observation.cameras:
        if not camera.rgb_png_base64:
            continue
        try:
            bitmap = base64.b64decode(camera.rgb_png_base64, validate=True)
            with Image.open(io.BytesIO(bitmap), formats=("PNG",)) as image, io.BytesIO() as data:
                if image.size != (camera.width, camera.height):
                    continue
                image.thumbnail((_CAMERA_MAX_DIMENSION, _CAMERA_MAX_DIMENSION))
                image.convert("RGB").save(data, format="JPEG", quality=75)
                encoded = base64.b64encode(data.getvalue()).decode("ascii")
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            continue
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
    return None


class NaturalLanguageDAGPlanner:
    """用当前应用的技能白名单规划任务并限制自修复次数。"""

    def __init__(
        self,
        skills: Sequence[SkillSpec],
        *,
        max_repair_attempts: int = _MAX_REPAIR_ATTEMPTS,
        allow_legacy_array: bool = False,
    ) -> None:
        if not 0 <= max_repair_attempts <= _MAX_REPAIR_ATTEMPTS:
            raise ValueError(f"规划修复次数必须在 0 到 {_MAX_REPAIR_ATTEMPTS} 之间")
        self._skills = {skill.name: skill for skill in skills}
        if len(self._skills) != len(skills):
            raise ValueError("规划技能目录包含重复技能名称")
        self._max_repair_attempts = max_repair_attempts
        self._allow_legacy_array = allow_legacy_array
        self._catalog: list[dict[str, Any]] = []
        self._validators: dict[str, Validator] = {}
        self._predicate_names = set(_ONLINE_PREDICATES)
        for skill in skills:
            schema = deepcopy(skill.input_schema)
            validator = validator_for(schema, default=Draft202012Validator)
            try:
                validator.check_schema(schema)
            except SchemaError as error:
                raise ValueError(f"技能 {skill.name!r} 的输入模式不是有效 JSON Schema") from error
            # 显式空注册表支持文档内引用，并禁止默认的远程检索。
            self._validators[skill.name] = validator(schema, registry=Registry())
            self._predicate_names.update(skill.preconditions, skill.postconditions)
            self._catalog.append(
                {
                    "name": skill.name,
                    "description": skill.description,
                    "input_schema": schema,
                    "preconditions": skill.preconditions,
                    "postconditions": skill.postconditions,
                }
            )
        self._system_prompt = _SYSTEM_PROMPT
        if self._skills.keys() >= set(_PICK_AND_PLACE):
            self._system_prompt += (
                "完整抓放且用户要求先观察定位时，按五步编排，后续步骤显式依赖前一步。"
                + " → ".join(_PICK_AND_PLACE)
                + "。仅查看桌面时只安排观测所需技能，仅回初始位/复位时只安排 home_arm。"
            )

    def plan(
        self,
        instruction: str,
        world_state: WorldState,
        request: _ModelRequest,
        *,
        icl_summary: Mapping[str, Any] | None = None,
        observation: ObservationPayload | None = None,
    ) -> NaturalLanguagePlan:
        predicates = {
            key: value
            for key, value in world_state.predicates.items()
            if key in self._predicate_names
        }
        context: dict[str, Any] = {
            "instruction": instruction,
            "world_state": self._world_summary(world_state, predicates),
            "skills": self._catalog,
        }
        if icl_summary is not None:
            context["icl_summary"] = dict(icl_summary)
        user_content = json.dumps(context, ensure_ascii=False, allow_nan=False)
        image = _compress_online_frame(observation)
        attempts = tokens = 0
        latency_ms = 0.0
        feedback: str | None = None
        while True:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ]
            if feedback is not None:
                messages.append({"role": "user", "content": feedback})
            response = request(messages, deepcopy(image))
            tokens += response.tokens
            latency_ms += response.latency_ms
            try:
                payload = _parse_plan(response.text, allow_legacy_array=self._allow_legacy_array)
                steps = self._validated_steps(payload.steps, predicates)
            except PlanValidationError as error:
                if attempts == self._max_repair_attempts:
                    raise PlanValidationError(
                        f"模型规划校验失败。{error}", repair_attempts=attempts
                    ) from None
                feedback = f"上次规划未通过校验。{error}。请根据该提示重新生成完整的 JSON 对象。"
                attempts += 1
                continue
            return NaturalLanguagePlan(
                steps=steps,
                reasoning_summary=payload.reasoning_summary.strip(),
                model_name=response.model,
                tier=response.tier,
                latency_ms=latency_ms,
                tokens=tokens,
                repair_attempts=attempts,
            )

    @staticmethod
    def _world_summary(world: WorldState, predicates: Mapping[str, bool]) -> dict[str, Any]:
        estop = predicates.get("estop_engaged")
        if estop is None and (estop_clear := predicates.get("estop_clear")) is not None:
            estop = not estop_clear
        summary: dict[str, Any] = {
            "entities": [
                {
                    "entity_id": entity.entity_id,
                    "label": entity.label,
                    "position_m": entity.position_m,
                    "confidence": entity.confidence,
                }
                for entity in world.entities.values()
            ],
            "predicates": predicates,
            "holding_object": predicates.get("holding_object"),
            "estop_engaged": estop,
        }
        if "table_center" in world.entities or world.proprio.get("table_anchors_m"):
            summary["spatial_frame"] = "顶视图向右为 +X、向上为 +Y（单位：米）"
        bounds = world.proprio.get("table_bounds_xy_m")
        if isinstance(bounds, list) and len(bounds) == 4:
            summary["table_bounds_xy_m"] = bounds
        return summary

    def _validated_steps(
        self, steps: list[_PlanStepPayload], predicates: Mapping[str, bool]
    ) -> tuple[SkillStep, ...]:
        by_id: dict[str, SkillStep] = {}
        for payload in steps:
            if payload.step_id in by_id:
                raise PlanValidationError(f"步骤标识 {payload.step_id[:80]!r} 重复")
            if payload.skill_name not in self._skills:
                raise PlanValidationError(f"规划引用了未启用的技能 {payload.skill_name[:80]!r}")
            current = SkillStep(
                payload.step_id, payload.skill_name, payload.inputs, tuple(payload.depends_on)
            )
            _check_inputs(current, self._validators[payload.skill_name])
            by_id[payload.step_id] = current
        for step in by_id.values():
            for dependency in step.depends_on:
                if dependency not in by_id:
                    raise PlanValidationError(
                        f"步骤 {step.step_id[:80]!r} 的依赖 {dependency[:80]!r} 不存在"
                    )
        graph = {step_id: step.depends_on for step_id, step in by_id.items()}
        try:
            order = tuple(TopologicalSorter(graph).static_order())
        except CycleError as error:
            cycle = " → ".join(repr(node[:80]) for node in error.args[1])
            raise PlanValidationError(f"步骤之间存在循环依赖 {cycle}") from None

        initial = {name for name, value in predicates.items() if value is True}
        ancestor_ids: dict[str, set[str]] = {}
        for index, step_id in enumerate(order):
            step = by_id[step_id]
            skill = self._skills[step.skill_name]
            ancestors = set(step.depends_on).union(
                *(ancestor_ids[dependency] for dependency in step.depends_on)
            )
            ancestor_ids[step_id] = ancestors
            available = initial.copy()
            for ancestor in order[:index]:
                if ancestor not in ancestors:
                    continue
                for effect in self._skills[by_id[ancestor].skill_name].postconditions:
                    available.add(effect)
                    if opposite := _OPPOSITE_PREDICATE.get(effect):
                        available.discard(opposite)
            missing = [name for name in skill.preconditions if name not in available]
            if missing:
                raise PlanValidationError(
                    f"步骤 {step_id[:80]!r} 的前置条件未满足 {', '.join(missing)}，"
                    "请调整依赖顺序或添加能提供该条件的依赖步骤"
                )
        return tuple(by_id[step_id] for step_id in order)
