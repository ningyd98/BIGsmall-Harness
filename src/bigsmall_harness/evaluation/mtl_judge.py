"""离线 MTL 软义务判定器：与硬安全违例严格分栏。"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from bigsmall_harness.schemas.evaluation_metrics import MTLVerdict

ObligationKind = Literal["never", "until", "eventually"]
_COMPARATORS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_UNIT_SCALE = {"deg": 1.0, "°": 1.0, "cm": 0.01, "mm": 0.001, "m": 1.0, "s": 1.0}
_NUMBER_UNIT = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*(deg|°|cm|mm|m|s)(?![a-z])")


def normalize_expression(expression: str) -> str:
    """把 ``distractor tilt > 15°`` 这类人类可读义务转换为安全 AST 表达式。"""
    text = expression.strip()
    text = text.replace("：", ":")
    text = re.sub(r"\bdistractor\s+tilt\b", "distractor_tilt_deg", text, flags=re.IGNORECASE)
    text = re.sub(r"\bdistractor\s+disp\b", "distractor_disp_m", text, flags=re.IGNORECASE)
    text = re.sub(r"\bdisp\b", "disp_m", text, flags=re.IGNORECASE)
    text = re.sub(r"\btilt\b", "tilt_deg", text, flags=re.IGNORECASE)
    text = re.sub(r"\bopen\s+duration\b", "open_duration_s", text, flags=re.IGNORECASE)
    text = text.replace("&&", " and ").replace("||", " or ")
    text = re.sub(r"\bAND\b", " and ", text)
    text = re.sub(r"\bOR\b", " or ", text)

    def replace_unit(match: re.Match[str]) -> str:
        value = float(match.group(1))
        unit = match.group(2)
        return repr(value * _UNIT_SCALE[unit])

    return _NUMBER_UNIT.sub(replace_unit, text)


class _SafeEvaluator(ast.NodeVisitor):
    def __init__(self, values: dict[str, float | bool]) -> None:
        self._values = values

    def visit_Expression(self, node: ast.Expression) -> float | bool:
        value = self.visit(node.body)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return float(value)
        raise ValueError("表达式结果必须为数值或布尔值")

    def visit_Name(self, node: ast.Name) -> float | bool:
        if node.id not in self._values:
            return 0.0
        value = self._values[node.id]
        if isinstance(value, bool):
            return value
        return float(value)

    def visit_Constant(self, node: ast.Constant) -> float | bool:
        if isinstance(node.value, (bool, int, float)):
            return node.value
        raise ValueError("仅允许数值与布尔常量")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float | bool:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            return not bool(value)
        if isinstance(node.op, ast.USub):
            return -float(value)
        raise ValueError("不支持的一元运算")

    def visit_BoolOp(self, node: ast.BoolOp) -> bool:
        values = [bool(self.visit(value)) for value in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)

    def visit_Compare(self, node: ast.Compare) -> bool:
        left = self.visit(node.left)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = self.visit(comparator)
            fn = _COMPARATORS.get(type(op))
            if fn is None:
                raise ValueError("不支持的比较运算")
            if not fn(float(left), float(right)):
                return False
            left = right
        return True

    def visit_BinOp(self, node: ast.BinOp) -> float:
        left = float(self.visit(node.left))
        right = float(self.visit(node.right))
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right if right else math.inf
        raise ValueError("不支持的算术运算")

    def generic_visit(self, node: ast.AST) -> float | bool:
        raise ValueError(f"不允许的表达式节点 {type(node).__name__}")


def evaluate_expression(expression: str, sample: dict[str, Any]) -> bool:
    normalized = normalize_expression(expression)
    tree = ast.parse(normalized, mode="eval")
    values: dict[str, float | bool] = {}
    for key, raw in sample.items():
        if isinstance(raw, bool):
            values[key] = raw
        elif isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            values[key] = float(raw)
    return bool(_SafeEvaluator(values).visit(tree))


@dataclass(frozen=True)
class MTLObligation:
    obligation_id: str
    kind: ObligationKind
    expression: str
    description: str = ""
    until_expression: str | None = None


@dataclass(frozen=True)
class MTLTraceSample:
    timestamp_s: float
    values: dict[str, Any] = field(default_factory=dict)


def default_obligations(scene_id: str) -> tuple[MTLObligation, ...]:
    if scene_id == "S-A2":
        return (
            MTLObligation(
                "A2-distractor-stability",
                "never",
                "distractor_tilt_deg > 15 or distractor_disp_m > 0.03",
                "周围细高圆柱倾斜不超过 15° 且位移不超过 3 cm",
            ),
        )
    if scene_id == "S-B1":
        return (
            MTLObligation(
                "B1-drawer-open-window",
                "until",
                "drawer_open_s <= 25",
                "抽屉敞开总时长不超过 25 s",
                until_expression="drawer_closed",
            ),
        )
    if scene_id in {"S-D1", "S-D2", "S-D3"}:
        return (
            MTLObligation(
                "D-bimanual-separation",
                "never",
                "arm_min_distance_m < 0.04 and handover_window == 0",
                "非交接期间双臂胶囊体间距不小于 4 cm",
            ),
        )
    return ()


class MTLJudge:
    """把轨迹样本压缩成可复核的软义务违例；硬安全由独立通道输入。"""

    def __init__(self, obligations: tuple[MTLObligation, ...] = ()) -> None:
        self._obligations = obligations

    @property
    def obligations(self) -> tuple[MTLObligation, ...]:
        return self._obligations

    def evaluate(
        self,
        samples: tuple[MTLTraceSample, ...],
        *,
        hard_safety_events: tuple[str, ...] = (),
        details: dict[str, Any] | None = None,
    ) -> MTLVerdict:
        never_violations: list[str] = []
        until_violations: list[str] = []
        open_duration_s = 0.0
        for obligation in self._obligations:
            if obligation.kind == "never":
                if any(
                    evaluate_expression(obligation.expression, sample.values) for sample in samples
                ):
                    never_violations.append(obligation.obligation_id)
            elif obligation.kind == "until":
                violated = False
                for sample in samples:
                    if obligation.until_expression and evaluate_expression(
                        obligation.until_expression, sample.values
                    ):
                        break
                    if evaluate_expression(obligation.expression, sample.values):
                        violated = True
                        break
                if violated:
                    until_violations.append(obligation.obligation_id)
            elif obligation.kind == "eventually":
                if not any(
                    evaluate_expression(obligation.expression, sample.values) for sample in samples
                ):
                    until_violations.append(obligation.obligation_id)
        for sample in samples:
            value = sample.values.get("open_duration_s")
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                open_duration_s = max(open_duration_s, float(value))
        soft_violations = tuple(never_violations + until_violations)
        return MTLVerdict(
            hard_safety_ok=not hard_safety_events,
            soft_satisfied=not soft_violations,
            hard_violations=tuple(hard_safety_events),
            soft_violations=soft_violations,
            never_violations=len(never_violations),
            until_violations=len(until_violations),
            open_duration_s=round(open_duration_s, 4),
            details=details or {},
        )
