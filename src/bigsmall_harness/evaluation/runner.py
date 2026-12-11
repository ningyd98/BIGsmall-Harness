"""Multi-profile batch & matrix evaluation runner with dry-run, resume-from, and provenance."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from bigsmall_harness.core.clock import ClockDomain
from bigsmall_harness.core.network import NetworkSchedule
from bigsmall_harness.core.recovery import ActionNode
from bigsmall_harness.core.safety import get_safety_limits
from bigsmall_harness.devtools.env_manager import default_repo_root, resolve_worker_launch
from bigsmall_harness.envs.registry import BUILTIN_BENCHMARKS, create_adapter
from bigsmall_harness.icl.package import verify_package
from bigsmall_harness.middleware import (
    CloudEdgeSchedulerMiddleware,
    CollaborationMode,
    ConsistencyGateMiddleware,
    EffectRecoveryMiddleware,
    GateAblationMode,
    HarnessMiddleware,
    MiddlewarePipeline,
    SafetyShieldMiddleware,
    WorldClockMiddleware,
)
from bigsmall_harness.protocols import (
    BenchmarkClient,
    HttpBenchmarkClient,
    InProcessBenchmarkClient,
    SubprocessBenchmarkHost,
)
from bigsmall_harness.runtime import (
    AgentRunConfig,
    BasePlanner,
    EmbodiedAgent,
    HoldPlanner,
    OpenAICompatPlanner,
    ScriptedPickPlacePlanner,
)
from bigsmall_harness.schemas import (
    EpisodeResultV1,
    ProvenanceRecord,
    TransportKind,
)

if TYPE_CHECKING:
    from bigsmall_harness.runtime.generalized_planner import VisionPlanClient

DEFAULT_MANIPULATION_RECOVERY_NODES: tuple[ActionNode, ...] = (
    ActionNode(
        step_id="approach_target",
        skill="APPROACH",
        irreversible=False,
        preconditions=(),
        effects=("gripper_open",),
        depends_on=(),
    ),
    ActionNode(
        step_id="grasp_target",
        skill="CLOSE_GRIPPER",
        irreversible=True,
        preconditions=("gripper_open",),
        effects=("gripper_holding_contact",),
        depends_on=("approach_target",),
    ),
    ActionNode(
        step_id="lift_target",
        skill="RETREAT",
        irreversible=False,
        preconditions=("gripper_holding_contact",),
        effects=("eef_lifted",),
        depends_on=("grasp_target",),
    ),
    ActionNode(
        step_id="release_target",
        skill="OPEN_GRIPPER",
        irreversible=True,
        preconditions=("eef_lifted",),
        effects=("gripper_open",),
        depends_on=("lift_target",),
    ),
)


class AgentPresetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(min_length=1)
    planner_kind: Literal["hold", "scripted_pick_place", "openai_compat", "generalized_scene"] = (
        "hold"
    )
    method: str = "M7_zs_full"
    use_cloud: bool = True
    cloud_policy: Literal["first", "every_turn", "periodic", "event"] = "first"
    cloud_period_s: float = Field(default=5.0, gt=0.0)
    force_plan: str | None = None
    cloud_model: str = "gpt-6.2-sol"
    cloud_base_url: str = "https://api.openai.com/v1"
    cloud_api_key_env: str = "OPENAI_API_KEY"
    require_paid_budget: bool = False
    edge_backend: str = "rules"
    edge_model: str = "qwen3-vl-candidate:4b-instruct"
    edge_base_url: str = "http://127.0.0.1:11434/v1"
    edge_api_key_env: str = "OLLAMA_API_KEY"
    model: str = "offline"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key_env: str = "OPENAI_API_KEY"
    is_cloud: bool = False
    reasoning_effort: str | None = None
    max_output_tokens: int = Field(default=384, ge=32, le=8192)
    allow_action_chunk: bool = False
    ordinary_ttl_s: float = Field(default=2.0, gt=0.0)
    system_prompt: str | None = None
    max_turns: int = Field(default=12, ge=1)
    keep_recent_turns: int = Field(default=4, ge=1)
    max_summary_chars: int = Field(default=4000, ge=100)
    compression_enabled: bool = True
    enable_edge_feedback: bool = True
    clock_domain: ClockDomain = "SIM_TIME_V1"
    pause_world_during_thinking: bool = False
    collaboration_mode: CollaborationMode = "ETEAC"
    max_cloud_calls: int = Field(default=20, ge=0)
    max_tokens: int = Field(default=500_000, ge=1)
    gate_mode: GateAblationMode = "full"
    enable_gate: bool = True
    enable_recovery: bool = True
    enable_safety_shield: bool = True
    enable_ft_shield: bool = True
    enable_compliance: bool = True
    dynamic_servo: bool = False
    adaptive_router: bool = False
    camera_policy: Literal["all", "single_view"] = "all"
    moka_overlay: bool = True
    replan_on_failure: bool = False
    safety_profile: str = "default"
    network_rtt_ms: float = Field(default=0.0, ge=0.0)
    network_loss_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    icl_package_path: str | None = None

    def config_sha256(self) -> str:
        data = self.model_dump(mode="json")
        if not self.require_paid_budget:
            data.pop("require_paid_budget")
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EvalMatrixSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    matrix_id: str = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    transport: TransportKind | None = None
    adapter_kwargs: dict[str, Any] = Field(default_factory=dict)
    tasks: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()
    agents: tuple[str, ...] = Field(min_length=1)
    tasks_by_agent: dict[str, tuple[str, ...]] = Field(default_factory=dict)


@dataclass(frozen=True)
class PlannedCase:
    case_id: str
    benchmark: str
    task_id: str
    seed: int
    instruction: str
    agent_id: str
    agent_config_sha256: str
    reused_from_run: str | None = None


def load_agent_preset(path: Path) -> AgentPresetConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AgentPresetConfig.model_validate(raw)


def load_eval_matrix(path: Path) -> tuple[EvalMatrixSpec, tuple[AgentPresetConfig, ...]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    spec = EvalMatrixSpec.model_validate(raw)
    base_dir = path.resolve().parent
    presets: list[AgentPresetConfig] = []
    for rel in spec.agents:
        candidate = Path(rel)
        if not candidate.is_absolute():
            from_matrix = (base_dir / candidate).resolve()
            candidate = (
                from_matrix if from_matrix.is_file() else (default_repo_root() / rel).resolve()
            )
        presets.append(load_agent_preset(candidate))
    for agent_id, tasks in spec.tasks_by_agent.items():
        if agent_id not in {preset.agent_id for preset in presets}:
            raise ValueError(f"unknown agent in matrix task scope: {agent_id}")
        if not tasks or (spec.tasks and not set(tasks) <= set(spec.tasks)):
            raise ValueError(f"invalid task scope for matrix agent: {agent_id}")
    return spec, tuple(presets)


def _build_planner(
    preset: AgentPresetConfig, *, cloud_client: VisionPlanClient | None = None
) -> BasePlanner:
    if preset.require_paid_budget and cloud_client is None:
        raise ValueError("This experiment preset requires the guarded Exp 12-Cloud runner")
    if cloud_client is not None and preset.planner_kind != "generalized_scene":
        raise ValueError("A guarded vision client requires a generalized planner")
    if preset.planner_kind == "hold":
        return HoldPlanner(hold_steps=min(2, preset.max_turns))
    if preset.planner_kind == "scripted_pick_place":
        return ScriptedPickPlacePlanner()
    if preset.planner_kind == "generalized_scene":
        from bigsmall_harness.runtime.generalized_planner import MethodScenePlanner

        return MethodScenePlanner(
            method=preset.method,
            use_cloud=preset.use_cloud,
            cloud_policy=preset.cloud_policy,
            cloud_period_s=preset.cloud_period_s,
            force_plan=preset.force_plan,
            cloud_model=preset.cloud_model,
            cloud_base_url=preset.cloud_base_url,
            cloud_api_key_env=preset.cloud_api_key_env,
            edge_backend=preset.edge_backend,
            edge_model=preset.edge_model,
            edge_base_url=preset.edge_base_url,
            edge_api_key_env=preset.edge_api_key_env,
            dynamic_servo=preset.dynamic_servo,
            adaptive_router=preset.adaptive_router,
            max_cloud_calls_per_episode=preset.max_cloud_calls,
            cloud_client=cloud_client,
        )
    return OpenAICompatPlanner(
        model=preset.model,
        base_url=preset.base_url,
        api_key_env=preset.api_key_env,
        is_cloud=preset.is_cloud,
        system_prompt=preset.system_prompt,
        reasoning_effort=preset.reasoning_effort,
        max_output_tokens=preset.max_output_tokens,
        allow_action_chunk=preset.allow_action_chunk,
        default_ordinary_ttl_s=preset.ordinary_ttl_s,
    )


def _build_pipeline(preset: AgentPresetConfig, *, seed: int) -> MiddlewarePipeline:
    net_sched = (
        NetworkSchedule(
            schedule_id=f"net-{preset.network_rtt_ms}ms-{preset.network_loss_rate}",
            rtt_ms=preset.network_rtt_ms,
            loss_rate=preset.network_loss_rate,
            seed=seed,
        )
        if (preset.network_rtt_ms > 0.0 or preset.network_loss_rate > 0.0)
        else None
    )
    mws: list[HarnessMiddleware] = [
        WorldClockMiddleware(
            clock_domain=preset.clock_domain,
            pause_world_during_thinking=preset.pause_world_during_thinking,
            network_schedule=net_sched,
        ),
        CloudEdgeSchedulerMiddleware(
            mode=preset.collaboration_mode,
            max_cloud_calls=preset.max_cloud_calls,
            max_tokens=preset.max_tokens,
        ),
    ]
    if preset.enable_gate:
        mws.append(ConsistencyGateMiddleware(mode=preset.gate_mode))
    if preset.enable_recovery:
        mws.append(
            EffectRecoveryMiddleware(
                task_nodes=DEFAULT_MANIPULATION_RECOVERY_NODES,
                local_skills=(
                    "MOVE_ABOVE",
                    "APPROACH",
                    "GRASP",
                    "CLOSE_GRIPPER",
                    "OPEN_GRIPPER",
                    "RETREAT",
                    "LIFT",
                    "PLACE",
                    "RELEASE",
                    "DIRECTIONAL_DELTA",
                    "EEF_POSE",
                    "ACTION_CHUNK",
                ),
            )
        )
    if preset.enable_safety_shield:
        mws.append(
            SafetyShieldMiddleware(
                limits=get_safety_limits(preset.safety_profile),
                enable_ft_shield=preset.enable_ft_shield,
            )
        )
    return MiddlewarePipeline(tuple(mws))


class HarnessEvalRunner:
    """Orchestrates reproducible evaluations across isolated multi-profile benchmark workers."""

    def __init__(
        self,
        *,
        results_root: Path,
        transport: TransportKind | None = None,
        benchmark_url: str | None = None,
        benchmark_token_env: str = "",
        adapter_kwargs: dict[str, Any] | None = None,
        repo_root: Path | None = None,
        worker_recycle_episodes: int = 4,
    ) -> None:
        self._results_root = results_root.resolve()
        self._transport = transport
        self._benchmark_url = benchmark_url
        self._benchmark_token_env = benchmark_token_env
        self._adapter_kwargs = dict(adapter_kwargs or {})
        self._repo_root = (repo_root or default_repo_root()).resolve()
        self._worker_recycle_episodes = max(1, worker_recycle_episodes)

    def _effective_transport(self, benchmark: str) -> TransportKind:
        if self._benchmark_url:
            return "http"
        if self._transport is not None:
            return self._transport
        entry = BUILTIN_BENCHMARKS.get(benchmark)
        if entry is not None and entry.default_transport in {
            "inprocess",
            "subprocess",
            "http",
            "docker",
        }:
            return entry.default_transport  # type: ignore[return-value]
        return "inprocess"

    def _open_client(
        self, benchmark: str
    ) -> tuple[BenchmarkClient, SubprocessBenchmarkHost | None]:
        transport = self._effective_transport(benchmark)
        if transport == "http" and self._benchmark_url:
            token = os.environ.get(self._benchmark_token_env) if self._benchmark_token_env else None
            return HttpBenchmarkClient(self._benchmark_url, auth_token=token), None
        if transport == "subprocess":
            entry = BUILTIN_BENCHMARKS[benchmark]
            py_exe, extra_env = resolve_worker_launch(
                entry.runtime_profile, repo_root=self._repo_root
            )
            host = SubprocessBenchmarkHost(
                entry.factory,
                adapter_kwargs=self._adapter_kwargs,
                python_executable=py_exe,
                extra_env=extra_env,
                startup_timeout_s=60.0,
                cwd=self._repo_root,
            )
            return host.start(), host
        adapter = create_adapter(benchmark, **self._adapter_kwargs)
        return InProcessBenchmarkClient(adapter), None

    def plan_cases(
        self,
        *,
        benchmark: str,
        presets: tuple[AgentPresetConfig, ...],
        task_filter: set[str] | None = None,
        seed_filter: set[int] | None = None,
        tasks_by_agent: dict[str, tuple[str, ...]] | None = None,
        resume_from: str | None = None,
    ) -> list[PlannedCase]:
        client, host = self._open_client(benchmark)
        try:
            manifest = client.manifest()
        finally:
            client.close()
            if host is not None:
                host.close()

        reusable: dict[str, EpisodeResultV1] = {}
        if resume_from:
            prev_cases_dir = self._results_root / resume_from / "cases"
            if prev_cases_dir.is_dir():
                for res_file in prev_cases_dir.glob("*/result.json"):
                    rec = EpisodeResultV1.model_validate_json(res_file.read_text(encoding="utf-8"))
                    if (
                        rec.status in {"COMPLETED", "FAILED", "SAFE_STOPPED"}
                        or rec.physical_success
                    ):
                        reusable[rec.case_id] = rec

        planned: list[PlannedCase] = []
        manifest_sha = manifest.canonical_sha256()
        for preset in presets:
            cfg_sha = preset.config_sha256()
            scoped_tasks = (tasks_by_agent or {}).get(preset.agent_id)
            for task in manifest.tasks:
                if task_filter and task.task_id not in task_filter:
                    continue
                if scoped_tasks is not None and task.task_id not in scoped_tasks:
                    continue
                for seed in task.seeds:
                    if seed_filter and seed not in seed_filter:
                        continue
                    safe_task = task.task_id.replace(":", "_")
                    case_id = f"{preset.agent_id}__{safe_task}__s{seed}"
                    reused = None
                    prev = reusable.get(case_id)
                    if (
                        prev is not None
                        and prev.provenance.manifest_sha256 == manifest_sha
                        and prev.provenance.agent_config_sha256 == cfg_sha
                    ):
                        reused = resume_from
                    planned.append(
                        PlannedCase(
                            case_id=case_id,
                            benchmark=benchmark,
                            task_id=task.task_id,
                            seed=seed,
                            instruction=task.instructions_by_seed.get(str(seed), task.instruction),
                            agent_id=preset.agent_id,
                            agent_config_sha256=cfg_sha,
                            reused_from_run=reused,
                        )
                    )
        return planned

    def run(
        self,
        *,
        run_id: str,
        benchmark: str,
        presets: tuple[AgentPresetConfig, ...],
        task_filter: set[str] | None = None,
        seed_filter: set[int] | None = None,
        tasks_by_agent: dict[str, tuple[str, ...]] | None = None,
        resume_from: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        planned = self.plan_cases(
            benchmark=benchmark,
            presets=presets,
            task_filter=task_filter,
            seed_filter=seed_filter,
            tasks_by_agent=tasks_by_agent,
            resume_from=resume_from,
        )
        transport = self._effective_transport(benchmark)
        if dry_run:
            return {
                "dry_run": True,
                "run_id": run_id,
                "benchmark": benchmark,
                "transport": transport,
                "total_cases": len(planned),
                "reused_cases": sum(1 for c in planned if c.reused_from_run),
                "cases_to_execute": sum(1 for c in planned if not c.reused_from_run),
                "cases": [asdict(c) for c in planned],
            }

        run_dir = self._results_root / run_id
        if run_dir.exists():
            raise FileExistsError(f"run_id directory already exists: {run_dir}")
        cases_dir = run_dir / "cases"
        cases_dir.mkdir(parents=True, exist_ok=False)

        preset_map = {p.agent_id: p for p in presets}
        results: list[EpisodeResultV1] = []
        total_n = len(planned)

        import shutil

        client, host = self._open_client(benchmark)
        executed_on_worker = 0
        try:
            manifest = client.manifest()
            manifest_sha = manifest.canonical_sha256()
            for idx, item in enumerate(planned, start=1):
                case_dir = cases_dir / item.case_id
                case_dir.mkdir(parents=True, exist_ok=True)
                if item.reused_from_run:
                    prev_case_dir = (
                        self._results_root / item.reused_from_run / "cases" / item.case_id
                    )
                    prev_file = prev_case_dir / "result.json"
                    reused_rec = EpisodeResultV1.model_validate_json(
                        prev_file.read_text(encoding="utf-8")
                    )
                    prev_trace = prev_case_dir / "trace"
                    if prev_trace.is_dir():
                        shutil.copytree(prev_trace, case_dir / "trace", dirs_exist_ok=True)
                    (case_dir / "reused_from.json").write_text(
                        json.dumps(
                            {"source_run": item.reused_from_run, "source_file": str(prev_file)},
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    (case_dir / "result.json").write_text(
                        reused_rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    results.append(reused_rec)
                    print(
                        f"[{idx}/{total_n}] {item.case_id} REUSED from {item.reused_from_run} "
                        f"status={reused_rec.status}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                if host is not None and executed_on_worker >= self._worker_recycle_episodes:
                    client.close()
                    host.close()
                    client, host = self._open_client(benchmark)
                    executed_on_worker = 0

                preset = preset_map[item.agent_id]
                icl_text = ""
                icl_sha: str | None = None
                if preset.icl_package_path:
                    pkg = verify_package(Path(preset.icl_package_path))
                    icl_text = pkg.render_memory_context()
                    icl_sha = pkg.manifest_sha256

                provenance = ProvenanceRecord(
                    benchmark=benchmark,
                    manifest_sha256=manifest_sha,
                    agent_id=preset.agent_id,
                    agent_config_sha256=preset.config_sha256(),
                    clock_domain=preset.clock_domain,
                    transport=transport,
                    safety_profile=preset.safety_profile,
                    icl_package_sha256=icl_sha,
                )
                agent = EmbodiedAgent(
                    planner=_build_planner(preset),
                    pipeline=_build_pipeline(preset, seed=item.seed),
                    config=AgentRunConfig(
                        agent_id=preset.agent_id,
                        max_turns=preset.max_turns,
                        keep_recent_turns=preset.keep_recent_turns,
                        max_summary_chars=preset.max_summary_chars,
                        compression_enabled=preset.compression_enabled,
                        enable_edge_feedback=preset.enable_edge_feedback,
                        replan_on_failure=preset.replan_on_failure,
                        local_recovery_enabled=preset.enable_recovery,
                        icl_context=icl_text,
                    ),
                )
                try:
                    rec = agent.run_episode(
                        client=client,
                        run_id=run_id,
                        case_id=item.case_id,
                        task_id=item.task_id,
                        seed=item.seed,
                        instruction=item.instruction,
                        provenance=provenance,
                        trace_dir=case_dir / "trace",
                    )
                    executed_on_worker += 1
                except Exception as exc:  # noqa: BLE001
                    rec = EpisodeResultV1(
                        run_id=run_id,
                        case_id=item.case_id,
                        benchmark=benchmark,
                        task_id=item.task_id,
                        seed=item.seed,
                        status="ERROR",
                        physical_success=False,
                        online_reported_complete=False,
                        score=0.0,
                        safety_violation=False,
                        failure_reason=f"RUNNER_EXCEPTION:{type(exc).__name__}:{exc}",
                        provenance=provenance,
                    )
                    if host is not None:
                        client.close()
                        host.close()
                        client, host = self._open_client(benchmark)
                        executed_on_worker = 0
                (case_dir / "result.json").write_text(
                    rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                results.append(rec)
                print(
                    f"[{idx}/{total_n}] {item.case_id} status={rec.status} "
                    f"succ={rec.physical_success} steps={rec.steps_executed} "
                    f"sim={rec.sim_duration_s:.2f}s wall={rec.wall_duration_s:.2f}s "
                    f"tokens={rec.prompt_tokens + rec.completion_tokens} "
                    f"gate_rej={rec.gate_rejections}",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            client.close()
            if host is not None:
                host.close()

        summary = summarize_run(
            run_id=run_id, benchmark=benchmark, results=results, resume_from=resume_from
        )
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary


def summarize_run(
    *,
    run_id: str,
    benchmark: str,
    results: list[EpisodeResultV1],
    resume_from: str | None = None,
) -> dict[str, Any]:
    total = len(results)
    succeeded = sum(1 for r in results if r.physical_success)
    return {
        "run_id": run_id,
        "benchmark": benchmark,
        "resume_from": resume_from,
        "generated_at": datetime.now(UTC).isoformat(),
        "total_cases": total,
        "succeeded_cases": succeeded,
        "success_rate": round(succeeded / total, 6) if total else 0.0,
        "mean_score": round(sum(r.score for r in results) / total, 6) if total else 0.0,
        "safety_violations": sum(1 for r in results if r.safety_violation),
        "completed_resubmissions": sum(r.completed_resubmissions for r in results),
        "total_cloud_requests": sum(r.cloud_requests for r in results),
        "total_edge_requests": sum(r.edge_requests for r in results),
        "total_tokens": sum(r.prompt_tokens + r.completion_tokens for r in results),
        "cases": [
            {
                "case_id": r.case_id,
                "task_id": r.task_id,
                "seed": r.seed,
                "status": r.status,
                "physical_success": r.physical_success,
                "score": r.score,
                "sim_duration_s": r.sim_duration_s,
            }
            for r in results
        ],
    }


def read_run_status(results_root: Path, run_id: str) -> dict[str, Any]:
    run_dir = results_root.resolve() / run_id
    summary_file = run_dir / "summary.json"
    if summary_file.is_file():
        data: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
        return data
    cases_dir = run_dir / "cases"
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    loaded = [
        EpisodeResultV1.model_validate_json(f.read_text(encoding="utf-8"))
        for f in sorted(cases_dir.glob("*/result.json"))
    ]
    benchmark = loaded[0].benchmark if loaded else "unknown"
    return summarize_run(run_id=run_id, benchmark=benchmark, results=loaded)
