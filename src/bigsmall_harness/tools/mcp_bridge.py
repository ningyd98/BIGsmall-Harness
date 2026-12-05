"""Lightweight JSON-RPC 2.0 MCP server bridge exposing any BIGsmall Toolkit."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TextIO

from bigsmall_harness.tools.toolkit import Toolkit


@dataclass(frozen=True)
class McpServerSpec:
    """Declarative connection spec aligned with SenseNova-RoboRSI McpServer."""

    name: str
    url: str | None = None
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    cwd: str | None = None
    tools: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("MCP server name must contain only letters, digits, or _")
        if bool(self.url) == bool(self.command):
            raise ValueError("set exactly one of url and command")
        if self.url and not self.url.startswith(("http://", "https://")):
            raise ValueError("MCP server URL must start with http:// or https://")


class ToolkitMcpServer:
    """Minimal JSON-RPC 2.0 MCP server (initialize, tools/list, tools/call) over stdio."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        server_name: str = "bigsmall-harness-mcp",
        server_version: str = "1.0.0",
    ) -> None:
        self._toolkit = toolkit
        self._name = server_name
        self._version = server_version

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": self._name, "version": self._version},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self._toolkit.get_mcp_specs()},
            }
        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return self._error(req_id, -32602, "arguments must be an object")
            res = self._toolkit.execute_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": not res.ok,
                    "content": [{"type": "text", "text": res.content}],
                    "structuredContent": {
                        "ok": res.ok,
                        "readonly": res.readonly,
                        "error_code": res.error_code,
                        "data": res.data,
                    },
                },
            }
        return self._error(req_id, -32601, f"method not found: {method}")

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        reader = stdin or sys.stdin
        writer = stdout or sys.stdout
        for line in reader:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                req = json.loads(stripped)
            except json.JSONDecodeError as exc:
                resp = self._error(None, -32700, f"parse error: {exc}")
            else:
                resp = self.handle_request(req)
            writer.write(json.dumps(resp, sort_keys=True) + "\n")
            writer.flush()
