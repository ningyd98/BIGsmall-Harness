"""Public skill registration, execution context, and result types."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Literal, cast

from bigsmall_harness.perception.models import WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload
from bigsmall_harness.tools.sandbox import SafeCodeSandbox
from bigsmall_harness.tools.toolkit import Toolkit, ToolResult

type SkillStatus = Literal["SUCCEEDED", "FAILED", "BLOCKED", "NEEDS_RECOVERY"]
type SkillImplementation = Callable[[SkillContext, dict[str, Any]], Iterable[ActionPayload]]


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str = ""
    version: str = "1.0.0"
    input_schema: dict[str, Any] = field(default_factory=dict)
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    irreversible: bool = False
    timeout_s: float = 10.0
    fallback_skill: str | None = None
    requires_hitl: bool = False
    input_schema_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("skill name and version are required")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("skill timeout must be positive and finite")


class ReadOnlyToolkit:
    """Expose only tools registered as read-only to skill implementations."""

    def __init__(self, toolkit: Toolkit) -> None:
        self._toolkit = toolkit

    def get_openai_specs(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._toolkit.list_tools() if spec.readonly]

    def execute_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        tools = self._toolkit.list_tools(advertised_only=False)
        if any(tool.name == name and tool.readonly for tool in tools):
            return self._toolkit.execute_tool(name, arguments)
        return ToolResult(
            ok=False,
            content=f"read-only tool is unavailable: {name}",
            readonly=True,
            error_code="READ_ONLY_TOOL_UNAVAILABLE",
        )


@dataclass(frozen=True)
class SkillContext:
    world_state: WorldState
    observation: ObservationPayload
    toolkit: ReadOnlyToolkit | Toolkit | None = None
    sandbox: SafeCodeSandbox | None = None
    fast_policy: object | None = None
    driver_name: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.toolkit, Toolkit):
            object.__setattr__(self, "toolkit", ReadOnlyToolkit(self.toolkit))


@dataclass(frozen=True)
class SkillExecutionResult:
    skill_name: str
    status: SkillStatus
    actions_emitted: tuple[ActionPayload, ...] = ()
    verified_postconditions: tuple[str, ...] = ()
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RegisteredSkill:
    spec: SkillSpec
    implementation: SkillImplementation


def skill(
    *,
    name: str,
    description: str = "",
    version: str = "1.0.0",
    input_schema: Mapping[str, Any] | None = None,
    input_schema_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    preconditions: tuple[str, ...] = (),
    postconditions: tuple[str, ...] = (),
    irreversible: bool = False,
    timeout_s: float = 10.0,
    fallback_skill: str | None = None,
    requires_hitl: bool = False,
) -> Callable[[SkillImplementation], SkillImplementation]:
    spec = SkillSpec(
        name=name,
        description=description,
        version=version,
        input_schema=dict(input_schema or {}),
        input_schema_overrides={
            driver: dict(schema) for driver, schema in (input_schema_overrides or {}).items()
        },
        preconditions=tuple(preconditions),
        postconditions=tuple(postconditions),
        irreversible=irreversible,
        timeout_s=timeout_s,
        fallback_skill=fallback_skill,
        requires_hitl=requires_hitl,
    )

    def decorate(implementation: SkillImplementation) -> SkillImplementation:
        implementation.__skill_spec__ = spec  # type: ignore[attr-defined]
        return implementation

    return decorate


class SkillRegistry:
    """Register decorated implementations directly or through package entry points."""

    def __init__(self) -> None:
        self._skills: dict[str, RegisteredSkill] = {}

    def register(self, implementation: SkillImplementation) -> SkillSpec:
        spec = getattr(implementation, "__skill_spec__", None)
        if not isinstance(spec, SkillSpec):
            raise TypeError("skill implementation must be decorated with @skill")
        if spec.name in self._skills:
            raise ValueError(f"skill is already registered: {spec.name!r}")
        self._skills[spec.name] = RegisteredSkill(spec, implementation)
        return spec

    def get(self, name: str) -> RegisteredSkill:
        return self._skills[name]

    def list(self) -> tuple[SkillSpec, ...]:
        return tuple(registered.spec for registered in self._skills.values())

    def discover(self) -> tuple[SkillSpec, ...]:
        added = []
        for plugin in metadata.entry_points(group="bigsmall_harness.skills"):
            implementation = cast(SkillImplementation, plugin.load())
            spec = getattr(implementation, "__skill_spec__", None)
            registered = self._skills.get(spec.name) if isinstance(spec, SkillSpec) else None
            if registered is not None and registered.implementation is implementation:
                continue
            added.append(self.register(implementation))
        return tuple(added)
