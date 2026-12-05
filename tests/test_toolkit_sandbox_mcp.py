from __future__ import annotations

import io
import json

from bigsmall_harness.tools import (
    McpServerSpec,
    SafeCodeSandbox,
    Toolkit,
    ToolkitMcpServer,
    ToolResult,
    readonly,
    validate_cap_ast,
)


def test_toolkit_readonly_and_truncation() -> None:
    tk = Toolkit(max_output_bytes=32)

    @readonly
    def inspect_scene(args: dict[str, object]) -> ToolResult:
        return ToolResult(ok=True, content=f"scene={args.get('name')} " + ("x" * 100))

    tk.register(
        name="inspect_scene",
        description="Read-only scene summary",
        input_schema={"type": "object", "properties": {"name": {"type": "string"}}},
        handler=inspect_scene,
    )
    res = tk.execute_tool("inspect_scene", {"name": "table"})
    assert res.ok is True
    assert res.readonly is True
    assert len(res.content.encode("utf-8")) <= 32
    assert len(tk.call_log) == 1
    assert tk.get_openai_specs()[0]["function"]["name"] == "inspect_scene"


def test_safe_code_sandbox_accepts_math_and_blocks_unsafe_or_gt_leak() -> None:
    sandbox = SafeCodeSandbox(max_waypoints=4)
    ok_res = sandbox.execute(
        "import math\n"
        "p = context['tcp_pose']\n"
        "waypoints = [(round(p[0] + 0.05, 3), p[1], round(p[2] - 0.02, 3))]\n",
        context={"tcp_pose": [0.35, 0.0, 0.25]},
    )
    assert ok_res.ok is True
    assert ok_res.waypoints == ((0.4, 0.0, 0.23),)

    for bad_code in (
        "import os\nwaypoints = [(0.3, 0.0, 0.2)]",
        "x = open('/etc/passwd')",
        "waypoints = [context.qpos[:3]]",
        "y = oracle_label",
        "z = ().__class__.__bases__",
    ):
        assert validate_cap_ast(bad_code), f"should reject: {bad_code}"
        res = sandbox.execute(bad_code)
        assert res.ok is False


def test_mcp_bridge_stdio_roundtrip() -> None:
    spec = McpServerSpec(name="sim_tools", command="python", args=("-m", "dummy"))
    assert spec.name == "sim_tools"

    tk = Toolkit()

    @readonly
    def ping(args: dict[str, object]) -> ToolResult:
        return ToolResult(ok=True, content=f"pong:{args.get('msg', '')}", data={"ok": True})

    tk.register(
        name="ping",
        description="Ping tool",
        input_schema={"type": "object"},
        handler=ping,
    )
    mcp = ToolkitMcpServer(tk)
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "ping", "arguments": {"msg": "hello"}},
                    }
                ),
            ]
        )
        + "\n"
    )
    stdout = io.StringIO()
    mcp.serve_stdio(stdin=stdin, stdout=stdout)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses[0]["result"]["serverInfo"]["name"] == "bigsmall-harness-mcp"
    assert responses[1]["result"]["tools"][0]["name"] == "ping"
    assert responses[2]["result"]["isError"] is False
    assert responses[2]["result"]["content"][0]["text"] == "pong:hello"
