"""AST-validated restricted Python sandbox for Safe Code-as-Policy (CaP) waypoint computation."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "qpos",
        "qvel",
        "object_position_m",
        "oracle_label",
        "ground_truth",
    }
)

ALLOWED_IMPORTS: frozenset[str] = frozenset({"math", "numpy"})


def _safe_import(
    name: str,
    globals_dict: Any = None,
    locals_dict: Any = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    del globals_dict, locals_dict, fromlist, level
    if name == "math":
        return math
    if name == "numpy":
        return np
    raise ImportError(f"import not permitted in SafeCodeSandbox: {name!r}")


SAFE_BUILTINS: dict[str, Any] = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    waypoints: tuple[tuple[float, float, float], ...] = ()
    actions: tuple[dict[str, Any], ...] = ()
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_cap_ast(code: str) -> list[str]:
    """Static AST security and anti-ground-truth-leakage gate for Code-as-Policy snippets."""
    violations: list[str] = []
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"SYNTAX_ERROR: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    violations.append(f"FORBIDDEN_IMPORT: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                violations.append(f"FORBIDDEN_IMPORT_FROM: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_IDENTIFIERS or node.id.startswith("__"):
                violations.append(f"FORBIDDEN_NAME: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_IDENTIFIERS or node.attr.startswith("__"):
                violations.append(f"FORBIDDEN_ATTR: {node.attr}")
    return violations


class SafeCodeSandbox:
    """Execute validated geometry/trajectory code and extract bounded waypoints/action chunks.

    Generated waypoints are NEVER dispatched straight to motors; callers must route them
    through ConsistencyGateMiddleware and SafetyShieldMiddleware before execution.
    """

    def __init__(self, *, max_waypoints: int = 8) -> None:
        self._max_waypoints = max_waypoints

    def execute(self, code: str, *, context: dict[str, Any] | None = None) -> SandboxResult:
        violations = validate_cap_ast(code)
        if violations:
            return SandboxResult(ok=False, error="; ".join(violations))

        scope: dict[str, Any] = {
            "__builtins__": SAFE_BUILTINS,
            "math": math,
            "np": np,
            "numpy": np,
            "context": dict(context or {}),
        }
        try:
            compiled = compile(code, "<safe_cap>", "exec")
            exec(compiled, scope, scope)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            return SandboxResult(ok=False, error=f"RUNTIME_ERROR: {type(exc).__name__}: {exc}")

        raw_waypoints = scope.get("waypoints", [])
        raw_actions = scope.get("actions", [])
        waypoints: list[tuple[float, float, float]] = []
        if raw_waypoints:
            if not isinstance(raw_waypoints, (list, tuple)):
                return SandboxResult(
                    ok=False, error="waypoints must be a list or tuple of 3D points"
                )
            if len(raw_waypoints) > self._max_waypoints:
                return SandboxResult(
                    ok=False,
                    error=f"waypoint count {len(raw_waypoints)} exceeds max {self._max_waypoints}",
                )
            for point in raw_waypoints:
                if not isinstance(point, (list, tuple)) or len(point) != 3:
                    return SandboxResult(ok=False, error=f"invalid 3D waypoint: {point!r}")
                coords = tuple(float(v) for v in point)
                if any(not math.isfinite(c) for c in coords):
                    return SandboxResult(ok=False, error=f"non-finite waypoint: {coords!r}")
                waypoints.append((coords[0], coords[1], coords[2]))

        actions: list[dict[str, Any]] = []
        if raw_actions:
            if not isinstance(raw_actions, (list, tuple)):
                return SandboxResult(ok=False, error="actions must be a list of dicts")
            if len(raw_actions) > self._max_waypoints:
                return SandboxResult(
                    ok=False,
                    error=f"action count {len(raw_actions)} exceeds max {self._max_waypoints}",
                )
            for item in raw_actions:
                if not isinstance(item, dict):
                    return SandboxResult(ok=False, error="each action must be a dict")
                actions.append(dict(item))

        return SandboxResult(
            ok=True,
            waypoints=tuple(waypoints),
            actions=tuple(actions),
            metadata={"ast_validated": True},
        )
