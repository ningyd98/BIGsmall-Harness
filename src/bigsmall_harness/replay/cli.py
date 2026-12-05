"""从命令行读取、复现和导出已落盘的会话。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register_replay_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("replay", help="检查会话、仿真复现、导出数据或整理反思")
    commands = parser.add_subparsers(dest="replay_cmd", required=True)

    inspect = commands.add_parser("inspect", help="读取会话时间轴和首次拦截证据")
    inspect.add_argument("session_dir", type=Path)

    repro = commands.add_parser("sim-repro", help="在本地仿真中复现原任务")
    repro.add_argument("session_dir", type=Path)
    repro.add_argument("--output-root", type=Path, required=True, help="新会话保存目录")
    repro.add_argument("--app", type=Path, help="显式指定受信任的应用 YAML")

    dataset = commands.add_parser("export-lerobot", help="导出 LeRobot v2 布局的在线轨迹")
    dataset.add_argument("session_dirs", type=Path, nargs="+")
    dataset.add_argument("--output", required=True, type=Path)
    dataset.add_argument("--format", choices=("auto", "jsonl", "parquet"), default="auto")

    reflection = commands.add_parser("reflect", help="按运行时证据生成中文反思草稿")
    reflection.add_argument("session_dirs", type=Path, nargs="+")
    reflection.add_argument("--output", required=True, type=Path)


def handle_replay(args: argparse.Namespace) -> dict[str, Any]:
    if args.replay_cmd == "inspect":
        from bigsmall_harness.replay.session_replay import inspect_session

        return inspect_session(args.session_dir)
    if args.replay_cmd == "sim-repro":
        from bigsmall_harness.replay.session_replay import reproduce_session

        return reproduce_session(args.session_dir, args.output_root, app_path=args.app)
    if args.replay_cmd == "export-lerobot":
        from bigsmall_harness.replay.lerobot_export import export_lerobot

        output = export_lerobot(args.session_dirs, args.output, format=args.format)
    else:
        from bigsmall_harness.replay.reflection import write_reflection

        output = write_reflection(args.session_dirs, args.output)
    return {"output": str(output)}
