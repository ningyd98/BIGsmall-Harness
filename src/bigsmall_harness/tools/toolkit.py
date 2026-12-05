"""Agent-facing Toolkit container inspired by SenseNova-RoboRSI with @readonly safety."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any


def readonly[F: Callable[..., Any]](func: F) -> F:
    """Mark a tool handler as side-effect free (must never advance physical world clock)."""
    func._readonly = True  # type: ignore[attr-defined]
    return func


def is_readonly(handler: Callable[..., Any]) -> bool:
    target: Any = handler
    while isinstance(target, partial):
        target = target.func
    target = getattr(target, "__func__", target)
    return bool(getattr(target, "_readonly", False))


def truncate_utf8(text: str, max_bytes: int, *, marker: str = "...[truncated]") -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 0:
        return ""
    marker_bytes = marker.encode("utf-8")
    if len(marker_bytes) >= max_bytes:
        return marker_bytes[:max_bytes].decode("utf-8", errors="ignore")
    body = encoded[: max_bytes - len(marker_bytes)].decode("utf-8", errors="ignore")
    return body + marker


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    readonly: bool = False
    error_code: str | None = None
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class LocalToolSpec:
    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: Callable[[dict[str, Any]], ToolResult]
    readonly: bool = False
    advertise: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"invalid tool name {self.name!r}; only letters, digits, _ allowed")

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.input_schema),
            },
        }

    def to_mcp_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
            "annotations": {"readOnlyHint": self.readonly},
        }


class Toolkit:
    """Registry and executor for agent tools with byte-budget enforcement and call tracing."""

    def __init__(self, *, max_output_bytes: int = 32_768) -> None:
        self._tools: dict[str, LocalToolSpec] = {}
        self._max_output_bytes = max_output_bytes
        self._call_log: list[dict[str, Any]] = []

    def add_tool(self, spec: LocalToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool registration: {spec.name!r}")
        effective_ro = spec.readonly or is_readonly(spec.handler)
        self._tools[spec.name] = LocalToolSpec(
            name=spec.name,
            description=spec.description,
            input_schema=spec.input_schema,
            handler=spec.handler,
            readonly=effective_ro,
            advertise=spec.advertise,
        )

    def register(
        self,
        *,
        name: str,
        description: str,
        input_schema: Mapping[str, Any],
        handler: Callable[[dict[str, Any]], ToolResult],
        readonly_tool: bool | None = None,
        advertise: bool = True,
    ) -> None:
        ro = is_readonly(handler) if readonly_tool is None else readonly_tool
        self.add_tool(
            LocalToolSpec(
                name=name,
                description=description,
                input_schema=input_schema,
                handler=handler,
                readonly=ro,
                advertise=advertise,
            )
        )

    def list_tools(self, *, advertised_only: bool = True) -> tuple[LocalToolSpec, ...]:
        return tuple(
            spec for spec in self._tools.values() if (not advertised_only or spec.advertise)
        )

    def get_openai_specs(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self.list_tools(advertised_only=True)]

    def get_mcp_specs(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_tool() for spec in self.list_tools(advertised_only=True)]

    @property
    def call_log(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._call_log)

    def execute_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                ok=False,
                content=f"unknown tool: {name}",
                error_code="UNKNOWN_TOOL",
                readonly=True,
            )
        t0 = time.monotonic()
        args_dict = dict(arguments or {})
        try:
            raw_result = spec.handler(args_dict)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            bounded = truncate_utf8(raw_result.content, self._max_output_bytes)
            result = ToolResult(
                ok=raw_result.ok,
                content=bounded,
                data=raw_result.data,
                readonly=spec.readonly,
                error_code=raw_result.error_code,
                elapsed_ms=round(elapsed_ms, 3),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            result = ToolResult(
                ok=False,
                content=truncate_utf8(f"{type(exc).__name__}: {exc}", self._max_output_bytes),
                error_code="TOOL_EXECUTION_ERROR",
                readonly=spec.readonly,
                elapsed_ms=round(elapsed_ms, 3),
            )
        self._call_log.append(
            {
                "tool": name,
                "readonly": spec.readonly,
                "ok": result.ok,
                "error_code": result.error_code,
                "elapsed_ms": result.elapsed_ms,
                "arguments_preview": truncate_utf8(
                    json.dumps(args_dict, sort_keys=True, default=str), 512
                ),
            }
        )
        return result
