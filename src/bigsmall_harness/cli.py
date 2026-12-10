"""Unified BIGsmall-Harness CLI: env, bench, agent, icl, dev, and safety."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from bigsmall_harness import __version__
from bigsmall_harness.devtools import (
    EnvDoctor,
    default_repo_root,
    format_shell_exports,
    freeze_directory_sha256,
    render_profile_exports,
    run_dev_checks,
    run_leak_audit,
    verify_safety_shield_status,
)
from bigsmall_harness.envs import create_adapter, list_benchmarks
from bigsmall_harness.evaluation import (
    AgentPresetConfig,
    ComparisonPolicy,
    HarnessEvalRunner,
    build_matrix_report,
    compare_results,
    export_trajectory_html,
    export_trajectory_rerun,
    load_agent_preset,
    load_eval_matrix,
    read_run_status,
)
from bigsmall_harness.icl import (
    ContextExports,
    build_package,
    inspect_package,
    materialize_package,
    snapshot_workspace,
    verify_package,
)
from bigsmall_harness.protocols import BenchmarkHttpServer
from bigsmall_harness.schemas import EpisodeResultV1, export_json_schemas
from bigsmall_harness.tools import Toolkit, ToolkitMcpServer, ToolResult, readonly


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bigsmall-harness", description=__doc__)
    parser.add_argument("--version", action="version", version=f"bigsmall-harness {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Environment & multi-runtime toolchain management
    env_p = sub.add_parser("env", help="inspect and configure isolated benchmark runtimes")
    env_sub = env_p.add_subparsers(dest="env_cmd", required=True)
    doc_p = env_sub.add_parser("doctor", help="run cross-platform read-only runtime doctor")
    doc_p.add_argument("--skip-probes", action="store_true")
    prof_p = env_sub.add_parser("profile", help="print shell exports for a named runtime profile")
    prof_p.add_argument("name")
    prof_p.add_argument("--json", action="store_true", dest="as_json")

    # 2. Benchmark orchestration (aligned with SenseNova-RoboRSI bench CLI)
    bench_p = sub.add_parser(
        "bench", help="list, serve, evaluate, compare, and export trajectories"
    )
    bench_sub = bench_p.add_subparsers(dest="bench_cmd", required=True)
    bench_sub.add_parser("list", help="list registered multi-backend benchmark adapters")

    serve_p = bench_sub.add_parser("serve", help="serve an isolated benchmark adapter over HTTP")
    serve_p.add_argument("--benchmark", required=True)
    serve_p.add_argument("--adapter-kwargs-json", default="{}")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)
    serve_p.add_argument("--token-env", default="")

    eval_p = bench_sub.add_parser("eval", help="run benchmark evaluation cases or matrix dry-run")
    eval_p.add_argument("--benchmark", default=None)
    eval_p.add_argument("--results-root", type=Path, required=True)
    eval_p.add_argument("--run-id", required=True)
    eval_p.add_argument("--agent-config", type=Path, action="append", default=[])
    eval_p.add_argument("--agent-matrix", type=Path, default=None)
    eval_p.add_argument("--adapter-kwargs-json", default="{}")
    eval_p.add_argument("--task", action="append", default=[])
    eval_p.add_argument("--seed", type=int, action="append", default=[])
    eval_p.add_argument("--transport", choices=["inprocess", "subprocess", "http"], default=None)
    eval_p.add_argument("--benchmark-url", default=None)
    eval_p.add_argument("--benchmark-token-env", default="")
    eval_p.add_argument("--resume-from", default=None)
    eval_p.add_argument("--dry-run", action="store_true")

    stat_p = bench_sub.add_parser("status", help="read status of a benchmark run")
    stat_p.add_argument("--results-root", type=Path, required=True)
    stat_p.add_argument("--run-id", required=True)

    cmp_p = bench_sub.add_parser("compare", help="compare two cases under ComparisonPolicy")
    cmp_p.add_argument("--results-root", type=Path, required=True)
    cmp_p.add_argument("--left-run", required=True)
    cmp_p.add_argument("--left-case", required=True)
    cmp_p.add_argument("--right-run", required=True)
    cmp_p.add_argument("--right-case", required=True)

    traj_p = bench_sub.add_parser("trajectory", help="export offline HTML trajectory inspector")
    traj_p.add_argument("--events", type=Path, required=True)
    traj_p.add_argument("--output", type=Path, required=True)
    traj_p.add_argument("--result-json", type=Path, default=None)

    rrd_p = bench_sub.add_parser("rerun", help="export episode trace to Rerun (.rrd)")
    rrd_p.add_argument("--events", type=Path, required=True)
    rrd_p.add_argument("--output", type=Path, required=True)
    rrd_p.add_argument("--result-json", type=Path, default=None)

    pareto_p = bench_sub.add_parser(
        "pareto-report", help="same-denominator multi-model Pareto report"
    )
    pareto_p.add_argument("--inputs", nargs="+", type=Path, required=True)
    pareto_p.add_argument("--output-md", type=Path, default=None)
    pareto_p.add_argument("--output-json", type=Path, default=None)
    pareto_p.add_argument("--plot", type=Path, default=None)

    mr_p = bench_sub.add_parser("matrix-report", help="aggregate matrix run into Markdown/JSON")
    mr_p.add_argument("--results-root", type=Path, required=True)
    mr_p.add_argument("--run-id", required=True)
    mr_p.add_argument("--output-md", type=Path, default=None)

    # 3. Hash-frozen ICL knowledge packages
    icl_p = sub.add_parser("icl", help="build, verify, materialize, and snapshot ICL packages")
    icl_sub = icl_p.add_subparsers(dest="icl_cmd", required=True)
    icl_b = icl_sub.add_parser("build", help="build a SHA-256 frozen ICL package")
    icl_b.add_argument("--source", type=Path, required=True)
    icl_b.add_argument("--destination", type=Path, required=True)
    icl_b.add_argument("--package-id", required=True)
    icl_b.add_argument("--memory", action="append", default=[], help="Title:rel/path.md")
    icl_v = icl_sub.add_parser("verify", help="verify SHA-256 hashes of an ICL package")
    icl_v.add_argument("package_dir", type=Path)
    icl_i = icl_sub.add_parser("inspect", help="inspect metadata and files of an ICL package")
    icl_i.add_argument("package_dir", type=Path)
    icl_m = icl_sub.add_parser(
        "materialize", help="copy verified ICL package to writable workspace"
    )
    icl_m.add_argument("package_dir", type=Path)
    icl_m.add_argument("workspace_dir", type=Path)
    icl_m.add_argument("--workspace-record", type=Path, required=True)
    icl_s = icl_sub.add_parser("snapshot", help="freeze modified workspace into a new ICL version")
    icl_s.add_argument("--workspace-record", type=Path, required=True)
    icl_s.add_argument("destination", type=Path)
    icl_s.add_argument("--package-id", required=True)

    # 4. Agent stdio MCP server
    agent_p = sub.add_parser("agent", help="agent runtime utilities and stdio MCP server")
    agent_sub = agent_p.add_subparsers(dest="agent_cmd", required=True)
    agent_sub.add_parser("mcp-serve", help="serve standard read-only harness tools over stdio MCP")

    # 5. Developer QA, leak audit, schema export, SHA-256 freeze
    dev_p = sub.add_parser("dev", help="developer QA, AST leak audit, schemas, and freezing")
    dev_sub = dev_p.add_subparsers(dest="dev_cmd", required=True)
    dev_sub.add_parser("check", help="run ruff format/lint, strict mypy, and AST leak audit")
    dev_sub.add_parser("leak-audit", help="run AST zero-ground-truth-leakage scan")
    frz_p = dev_sub.add_parser("freeze", help="write SHA-256 freeze manifest for a directory")
    frz_p.add_argument("target_dir", type=Path)
    frz_p.add_argument("--output", type=Path, default=None)
    sch_p = dev_sub.add_parser("schemas", help="export v1 JSON schemas to configs/schemas")
    sch_p.add_argument("--output", type=Path, default=None)

    # 6. Safety boundary
    safe_p = sub.add_parser("safety", help="verify SafetyShield limits and LOCKED hardware gate")
    safe_sub = safe_p.add_subparsers(dest="safety_cmd", required=True)
    safe_sub.add_parser("verify-shield", help="verify SafetyShield limits and LOCKED gate")
    safe_sub.add_parser("status", help="report hardware safety gate status")

    from bigsmall_harness.app.cli import register_commands
    from bigsmall_harness.replay.cli import register_replay_commands

    register_commands(sub)
    register_replay_commands(sub)
    return parser


def _handle_env(args: argparse.Namespace) -> int:
    if args.env_cmd == "doctor":
        report = EnvDoctor().run(skip_subprocess_probes=args.skip_probes)
        _emit_json(report.to_dict())
        return 0 if report.ok else 1
    if args.env_cmd == "profile":
        exports, warnings = render_profile_exports(args.name)
        if args.as_json:
            _emit_json({"profile": args.name, "exports": exports, "warnings": list(warnings)})
        else:
            for warn in warnings:
                print(f"# WARNING: {warn}", file=sys.stderr)
            print(format_shell_exports(exports))
        return 0
    return 1


def _handle_bench(args: argparse.Namespace) -> int:
    if args.bench_cmd == "pareto-report":
        from bigsmall_harness.models.registry import markdown_report, pareto_report

        pareto = pareto_report(list(args.inputs))
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(markdown_report(pareto), encoding="utf-8")
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(pareto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if args.plot is not None:
            try:
                import matplotlib.pyplot as plt

                figure, axis = plt.subplots(figsize=(6, 4), dpi=300)
                for point in pareto["points"]:
                    axis.scatter(point["mean_cost_usd"], point["success_rate"], s=36)
                    axis.annotate(point["method"], (point["mean_cost_usd"], point["success_rate"]))
                axis.set_xlabel("$ / episode")
                axis.set_ylabel("success rate")
                axis.set_ylim(0, 1.05)
                figure.tight_layout()
                args.plot.parent.mkdir(parents=True, exist_ok=True)
                figure.savefig(args.plot, dpi=300)
                plt.close(figure)
            except ImportError:
                pareto["plot_warning"] = "matplotlib unavailable"
        _emit_json(pareto)
        return 0
    if args.bench_cmd == "list":
        _emit_json({"benchmarks": [asdict(b) for b in list_benchmarks()]})
        return 0
    if args.bench_cmd == "serve":
        token = os.environ.get(args.token_env) if args.token_env else None
        kwargs = json.loads(args.adapter_kwargs_json)
        adapter = create_adapter(args.benchmark, **kwargs)
        server = BenchmarkHttpServer(adapter, host=args.host, port=args.port, auth_token=token)
        _emit_json({"status": "serving", "benchmark": args.benchmark, "url": server.base_url})
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.close()
        return 0
    if args.bench_cmd == "eval":
        benchmark = args.benchmark
        transport = args.transport
        adapter_kwargs: dict[str, Any] = json.loads(args.adapter_kwargs_json)
        task_filter: set[str] | None = set(args.task) if args.task else None
        seed_filter: set[int] | None = set(args.seed) if args.seed else None
        tasks_by_agent: dict[str, tuple[str, ...]] | None = None

        if args.agent_matrix is not None:
            matrix_spec, presets = load_eval_matrix(args.agent_matrix)
            tasks_by_agent = matrix_spec.tasks_by_agent
            benchmark = benchmark or matrix_spec.benchmark
            transport = transport or matrix_spec.transport
            merged_kwargs = dict(matrix_spec.adapter_kwargs)
            merged_kwargs.update(adapter_kwargs)
            adapter_kwargs = merged_kwargs
            if task_filter is None and matrix_spec.tasks:
                task_filter = set(matrix_spec.tasks)
            if seed_filter is None and matrix_spec.seeds:
                seed_filter = set(matrix_spec.seeds)
        else:
            presets = (
                tuple(load_agent_preset(p) for p in args.agent_config)
                if args.agent_config
                else (AgentPresetConfig(agent_id="hold-default", planner_kind="hold"),)
            )
        if not benchmark:
            raise ValueError("--benchmark is required unless provided via --agent-matrix")
        runner = HarnessEvalRunner(
            results_root=args.results_root,
            transport=transport,
            benchmark_url=args.benchmark_url,
            benchmark_token_env=args.benchmark_token_env,
            adapter_kwargs=adapter_kwargs,
        )
        summary = runner.run(
            run_id=args.run_id,
            benchmark=benchmark,
            presets=presets,
            task_filter=task_filter,
            seed_filter=seed_filter,
            tasks_by_agent=tasks_by_agent,
            resume_from=args.resume_from,
            dry_run=args.dry_run,
        )
        _emit_json(summary)
        return 0
    if args.bench_cmd == "status":
        _emit_json(read_run_status(args.results_root, args.run_id))
        return 0
    if args.bench_cmd == "compare":
        left_p = args.results_root / args.left_run / "cases" / args.left_case / "result.json"
        right_p = args.results_root / args.right_run / "cases" / args.right_case / "result.json"
        left = EpisodeResultV1.model_validate_json(left_p.read_text(encoding="utf-8"))
        right = EpisodeResultV1.model_validate_json(right_p.read_text(encoding="utf-8"))
        report = compare_results(left, right, policy=ComparisonPolicy())
        _emit_json(report.to_dict())
        return 0 if report.comparable else 2
    if args.bench_cmd == "trajectory":
        out = export_trajectory_html(args.events, args.output, result_json=args.result_json)
        _emit_json({"index_html": str(out)})
        return 0
    if args.bench_cmd == "rerun":
        out = export_trajectory_rerun(args.events, args.output, result_json=args.result_json)
        _emit_json({"rrd": str(out)})
        return 0
    if args.bench_cmd == "matrix-report":
        rep = build_matrix_report(args.results_root, args.run_id, output_md=args.output_md)
        _emit_json({k: v for k, v in rep.items() if k != "markdown"})
        return 0
    return 1


def _handle_icl(args: argparse.Namespace) -> int:
    if args.icl_cmd == "build":
        mem_items: list[tuple[str, str]] = []
        for raw_item in args.memory:
            if ":" not in raw_item:
                raise ValueError("--memory entries must use 'Title:rel/path.md' format")
            title, rel = raw_item.split(":", 1)
            mem_items.append((title, rel))
        pkg = build_package(
            args.source,
            args.destination,
            package_id=args.package_id,
            exports=ContextExports(memory=tuple(mem_items)),
        )
        _emit_json(
            {
                "package_id": pkg.package_id,
                "root": str(pkg.root),
                "manifest_sha256": pkg.manifest_sha256,
                "file_count": len(pkg.files),
            }
        )
        return 0
    if args.icl_cmd == "verify":
        pkg = verify_package(args.package_dir)
        _emit_json(
            {
                "verified": True,
                "package_id": pkg.package_id,
                "manifest_sha256": pkg.manifest_sha256,
                "file_count": len(pkg.files),
            }
        )
        return 0
    if args.icl_cmd == "inspect":
        _emit_json(inspect_package(args.package_dir))
        return 0
    if args.icl_cmd == "materialize":
        ws = materialize_package(
            args.package_dir, args.workspace_dir, receipt_path=args.workspace_record
        )
        _emit_json({"workspace": str(ws), "receipt": str(args.workspace_record.resolve())})
        return 0
    if args.icl_cmd == "snapshot":
        pkg = snapshot_workspace(
            args.workspace_record, args.destination, package_id=args.package_id
        )
        _emit_json(
            {
                "package_id": pkg.package_id,
                "root": str(pkg.root),
                "manifest_sha256": pkg.manifest_sha256,
                "parent_manifest_sha256": pkg.metadata.get("icl", {}).get("parent_manifest_sha256"),
            }
        )
        return 0
    return 1


def _handle_agent(args: argparse.Namespace) -> int:
    if args.agent_cmd == "mcp-serve":
        tk = Toolkit()

        @readonly
        def harness_benchmarks(_args: dict[str, Any]) -> ToolResult:
            items = [asdict(b) for b in list_benchmarks()]
            return ToolResult(
                ok=True, content=json.dumps(items, sort_keys=True), data={"benchmarks": items}
            )

        @readonly
        def harness_safety(_args: dict[str, Any]) -> ToolResult:
            status = verify_safety_shield_status()
            return ToolResult(ok=True, content=json.dumps(status, sort_keys=True), data=status)

        tk.register(
            name="harness_list_benchmarks",
            description="List registered BIGsmall-Harness benchmarks and adapter readiness.",
            input_schema={"type": "object", "properties": {}},
            handler=harness_benchmarks,
        )
        tk.register(
            name="harness_safety_status",
            description="Inspect SafetyShield rules and verify LOCKED hardware boundary.",
            input_schema={"type": "object", "properties": {}},
            handler=harness_safety,
        )
        ToolkitMcpServer(tk).serve_stdio()
        return 0
    return 1


def _handle_dev(args: argparse.Namespace) -> int:
    root = default_repo_root()
    if args.dev_cmd == "check":
        report = run_dev_checks(root)
        _emit_json(report)
        return 0 if report["ok"] else 1
    if args.dev_cmd == "leak-audit":
        audit = run_leak_audit(root)
        _emit_json(audit.to_dict())
        return 0 if audit.ok else 1
    if args.dev_cmd == "freeze":
        _emit_json(freeze_directory_sha256(args.target_dir, output_manifest=args.output))
        return 0
    if args.dev_cmd == "schemas":
        target = args.output or (root / "configs" / "schemas")
        written = export_json_schemas(target, include_app=True)
        _emit_json({"written": {k: str(v) for k, v in written.items()}})
        return 0
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    from bigsmall_harness.app.cli import COMMANDS, handle_command

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "env":
            return _handle_env(args)
        if args.command == "bench":
            return _handle_bench(args)
        if args.command == "icl":
            return _handle_icl(args)
        if args.command == "agent":
            return _handle_agent(args)
        if args.command == "dev":
            return _handle_dev(args)
        if args.command == "safety":
            status = verify_safety_shield_status()
            _emit_json(status)
            return 0 if status["ok"] else 1
        if args.command in COMMANDS:
            return handle_command(args)
        if args.command == "replay":
            from bigsmall_harness.replay.cli import handle_replay

            _emit_json(handle_replay(args))
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"bigsmall-harness {args.command}: {exc}", file=sys.stderr)
        return 1
    return 1
