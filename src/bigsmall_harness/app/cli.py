"""具身应用、Studio、驱动和技能的命令行入口。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from bigsmall_harness.app.runtime import EmbodiedApp
from bigsmall_harness.app.spec import AppSpec
from bigsmall_harness.devtools.scaffold import scaffold_workstation
from bigsmall_harness.drivers import DriverRegistry
from bigsmall_harness.policies import MockVLAPolicyServer, PolicyRegistry, VLAHttpPolicyClient

_SERVER = "http://127.0.0.1:7860"
COMMANDS = frozenset({"init", "app", "studio", "driver", "skill", "policy"})


def _app_config(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--app", type=Path, required=required, help="应用 YAML 路径")
    parser.add_argument("--profile", type=Path, help="可选的配置覆盖 YAML")


def _serve_parser(parser: argparse.ArgumentParser) -> None:
    _app_config(parser)
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")


def register_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    init = sub.add_parser("init", help="生成具身应用脚手架")
    init.add_argument("project_dir", type=Path)
    init.add_argument("--template", choices=("arm-workstation",), default="arm-workstation")

    _serve_parser(sub.add_parser("studio", help="启动中文 Web Studio"))
    app = sub.add_parser("app", help="运行和控制具身应用").add_subparsers(
        dest="app_cmd", required=True
    )
    run = app.add_parser("run", help="在本地执行一条任务指令")
    _app_config(run)
    run.add_argument("instruction")
    _serve_parser(app.add_parser("serve", help="启动长期运行的应用控制服务"))
    for command, label in (
        ("status", "查看运行状态"),
        ("send", "提交任务"),
        ("pause", "暂停任务"),
        ("resume", "恢复任务"),
        ("cancel", "取消任务"),
        ("estop", "急停或复位"),
        ("hitl", "处理人工审批"),
    ):
        parser = app.add_parser(command, help=label)
        parser.add_argument("--server", default=_SERVER)
        if command in {"pause", "resume", "cancel"}:
            parser.add_argument("mission_id")
        elif command == "send":
            parser.add_argument("instruction")
            parser.add_argument("--preempt", action="store_true")
        elif command == "estop":
            parser.add_argument("--reason", default="命令行急停")
            parser.add_argument("--reset", action="store_true")
            parser.add_argument("--operator-id", default="命令行操作者")
        elif command == "hitl":
            parser.add_argument("request_id")
            parser.add_argument(
                "decision", choices=("approve", "reject", "modify", "cancel_mission")
            )
            parser.add_argument("--operator-id", default="命令行操作者")
            parser.add_argument("--action-json")

    drivers = sub.add_parser("driver", help="列出和检查具身本体驱动").add_subparsers(
        dest="driver_cmd", required=True
    )
    drivers.add_parser("list", help="列出可用驱动")
    for name, label in (("inspect", "查看驱动能力"), ("test", "检查驱动观测连通性")):
        parser = drivers.add_parser(name, help=label)
        parser.add_argument("driver_id")

    skills = sub.add_parser("skill", help="查看和调试技能").add_subparsers(
        dest="skill_cmd", required=True
    )
    _app_config(skills.add_parser("list", help="列出已启用技能"), required=False)
    for name, label in (("inspect", "查看技能契约"), ("run", "运行指定技能")):
        parser = skills.add_parser(name, help=label)
        parser.add_argument("name")
        _app_config(parser, required=False)
        if name == "run":
            parser.add_argument("--inputs-json", default="{}")

    policies = sub.add_parser("policy", help="管理快环策略和本地测试服务").add_subparsers(
        dest="policy_cmd", required=True
    )
    policies.add_parser("list", help="列出策略插件")
    mock = policies.add_parser("serve-mock", help="启动本机 VLA 模拟服务")
    mock.add_argument("--host", default="127.0.0.1")
    mock.add_argument("--port", type=int, default=8766)
    mock.add_argument("--chunk-size", type=int, default=4)
    ping = policies.add_parser("ping", help="检查策略服务健康度")
    ping.add_argument("url")
    ping.add_argument("--timeout", type=float, default=1.0)
    for parser in (mock, ping):
        parser.add_argument(
            "--protocol-adapter",
            default="bigsmall_v1",
            choices=("bigsmall_v1", "lerobot_http", "openvla_http"),
        )


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


def _load(args: argparse.Namespace) -> EmbodiedApp:
    return (
        EmbodiedApp.from_yaml(args.app, profile=args.profile)
        if args.app
        else EmbodiedApp(AppSpec())
    )


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from bigsmall_harness.studio.server import create_studio_app
    except ImportError as exc:
        raise RuntimeError("请先安装 BIGsmall-Harness 的 studio 可选依赖") from exc
    uvicorn.run(create_studio_app(_load(args)), host=args.host, port=args.port)
    return 0


def _remote(args: argparse.Namespace) -> int:
    command = args.app_cmd
    payload: dict[str, Any] = {}
    if command == "status":
        path = "/api/state"
    elif command == "send":
        path, payload = "/api/missions", {"instruction": args.instruction, "preempt": args.preempt}
    elif command == "estop":
        path = "/api/estop/reset" if args.reset else "/api/estop"
        payload = {"operator_id": args.operator_id} if args.reset else {"reason": args.reason}
    elif command == "hitl":
        path = f"/api/hitl/{args.request_id}/resolve"
        payload = {"decision": args.decision, "operator_id": args.operator_id}
        if args.action_json is not None:
            payload["modified_action"] = json.loads(args.action_json)
    else:
        path = f"/api/missions/{args.mission_id}/{command}"
    with httpx.Client(base_url=args.server, timeout=15, trust_env=False) as client:
        response = client.get(path) if command == "status" else client.post(path, json=payload)
    _print(response.json())
    return 0 if response.is_success else 1


def _policy(args: argparse.Namespace) -> int:
    if args.policy_cmd == "list":
        _print({"policies": PolicyRegistry().names()})
        return 0
    if args.policy_cmd == "ping":
        policy = VLAHttpPolicyClient(
            args.url, protocol_adapter=args.protocol_adapter, timeout_s=args.timeout
        )
        try:
            ok = policy.health()
            _print({"connected": ok, "url": args.url})
            return 0 if ok else 1
        finally:
            policy.close()
    server = MockVLAPolicyServer(
        args.host, args.port, protocol_adapter=args.protocol_adapter, chunk_size=args.chunk_size
    )
    try:
        _print({"url": server.url, "protocol_adapter": args.protocol_adapter})
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


def handle_command(args: argparse.Namespace) -> int:
    if args.command == "policy":
        return _policy(args)
    if args.command == "init":
        target = scaffold_workstation(args.project_dir)
        _print({"应用": str(target / "app.yaml"), "说明": str(target / "README.md")})
        return 0
    if args.command == "studio" or (args.command == "app" and args.app_cmd == "serve"):
        return _serve(args)
    if args.command == "app":
        if args.app_cmd != "run":
            return _remote(args)
        app = _load(args)
        try:
            record = app.run_once(args.instruction)
            _print(record.model_dump(mode="json"))
            return 0 if record.status == "SUCCEEDED" else 1
        finally:
            app.stop()
    if args.command == "driver":
        registry = DriverRegistry()
        if args.driver_cmd == "list":
            _print({"drivers": registry.names()})
            return 0
        driver = registry.create(args.driver_id)
        try:
            if args.driver_cmd == "test":
                driver.connect()
                obs = driver.read_observation()
                _print(
                    {
                        "health": driver.health().model_dump(mode="json"),
                        "observation_id": obs.observation_id,
                    }
                )
            else:
                _print(driver.capabilities().model_dump(mode="json"))
            return 0
        finally:
            driver.disconnect()
    app = _load(args)
    if args.skill_cmd == "list":
        _print({"skills": [asdict(app.skills.get(name).spec) for name in app.spec.skills]})
        return 0
    if args.skill_cmd == "inspect":
        _print(asdict(app.skills.get(args.name).spec))
        return 0
    try:
        app.start()
        mission = app.invoke_skill(args.name, json.loads(args.inputs_json))
        record = app.missions.wait(mission.mission_id)
        _print(record.model_dump(mode="json"))
        return 0 if record.status == "SUCCEEDED" else 1
    finally:
        app.stop()
