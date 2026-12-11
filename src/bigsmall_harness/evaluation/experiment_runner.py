"""v1.3 受控批量实验执行器：硬预算、原子落盘、断点续跑与全分母汇总。"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from typing import TYPE_CHECKING, Any

from bigsmall_harness.devtools.dev_runner import freeze_directory_sha256
from bigsmall_harness.evaluation.runner import (
    AgentPresetConfig,
    _build_pipeline,
    _build_planner,
    load_agent_preset,
)
from bigsmall_harness.protocols import InProcessBenchmarkClient
from bigsmall_harness.runtime import AgentRunConfig, EmbodiedAgent
from bigsmall_harness.schemas import EpisodeResultV1, ProvenanceRecord

if TYPE_CHECKING:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
    from bigsmall_harness.runtime import BasePlanner


@dataclass(frozen=True)
class BudgetPolicy:
    cap_usd: float
    prompt_usd_per_1k: float = 0.01
    completion_usd_per_1k: float = 0.03
    guard_fraction: float = 0.92
    min_disk_gb: float = 30.0
    max_infra_error_rate: float = 0.05

    def case_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.prompt_usd_per_1k + completion_tokens * self.completion_usd_per_1k
        ) / 1000.0


@dataclass(frozen=True)
class Telemetry:
    vram_gb: float
    ram_gb: float
    cpu_percent: float


def sample_telemetry() -> Telemetry:
    vram = 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vram = float(proc.stdout.strip().splitlines()[0]) / 1024.0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        vram = 0.0
    ram = 0.0
    try:
        memory: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0])
        ram = (memory.get("MemTotal", 0) - memory.get("MemAvailable", 0)) / (1024 * 1024)
    except (OSError, ValueError):
        ram = 0.0
    cpu = 0.0
    try:
        cpu = min(100.0, os.getloadavg()[0] / max(1, os.cpu_count() or 1) * 100.0)
    except OSError:
        cpu = 0.0
    return Telemetry(round(vram, 3), round(ram, 3), round(cpu, 2))


def _peak_telemetry(first: Telemetry, second: Telemetry) -> Telemetry:
    return Telemetry(
        max(first.vram_gb, second.vram_gb),
        max(first.ram_gb, second.ram_gb),
        max(first.cpu_percent, second.cpu_percent),
    )


class _CaseTelemetrySampler:
    def __init__(self, interval_s: float | None) -> None:
        self._interval_s = interval_s
        self._done = Event()
        self._worker: Thread | None = None
        self.peak = Telemetry(0.0, 0.0, 0.0)
        self.samples = 0

    def _sample(self) -> None:
        self.peak = _peak_telemetry(self.peak, sample_telemetry())
        self.samples += 1

    def _sample_until_done(self, interval_s: float) -> None:
        while not self._done.wait(interval_s):
            self._sample()

    def __enter__(self) -> _CaseTelemetrySampler:
        self._sample()
        if self._interval_s is not None:
            self._worker = Thread(
                target=self._sample_until_done,
                args=(self._interval_s,),
                name="experiment-telemetry",
                daemon=True,
            )
            self._worker.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        if self._worker is not None:
            self._worker.join()
        self._sample()


class BudgetGuard:
    def __init__(self, policy: BudgetPolicy) -> None:
        self.policy = policy
        self.spent_usd = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.policy.cap_usd * self.policy.guard_fraction

    def charge(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = self.policy.case_cost(prompt_tokens, completion_tokens)
        self.spent_usd += cost
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        return cost

    def ledger(self, experiment: str) -> dict[str, Any]:
        return {
            "experiment": experiment,
            "cap_usd": self.policy.cap_usd,
            "spent_usd": round(self.spent_usd, 6),
            "remaining_usd": round(max(0.0, self.policy.cap_usd - self.spent_usd), 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": self.calls,
            "guard_fraction": self.policy.guard_fraction,
        }


def _estimated_case_cost(preset: AgentPresetConfig, budget: BudgetPolicy) -> float:
    if not preset.use_cloud:
        return 0.0
    calls = {"first": 1, "event": 1, "periodic": 10, "every_turn": 12}.get(preset.cloud_policy, 1)
    tokens = calls * 900
    return budget.case_cost(int(tokens * 0.9), int(tokens * 0.1))


def _matches_case(
    record: EpisodeResultV1, case_id: str, task_id: str, seed: int, provenance: ProvenanceRecord
) -> bool:
    stamp = record.provenance
    return (
        record.case_id == case_id
        and record.task_id == task_id
        and record.seed == seed
        and record.benchmark == provenance.benchmark
        and stamp.benchmark == provenance.benchmark
        and stamp.manifest_sha256 == provenance.manifest_sha256
        and stamp.agent_id == provenance.agent_id
        and stamp.agent_config_sha256 == provenance.agent_config_sha256
        and stamp.clock_domain == provenance.clock_domain
        and stamp.transport == provenance.transport
        and stamp.safety_profile == provenance.safety_profile
    )


def _publish_json(path: Path, raw: str) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".partial", delete_on_close=False
    ) as stream:
        stream.write(raw)
        stream.close()
        Path(stream.name).replace(path)


class ExperimentRunner:
    def __init__(
        self,
        *,
        results_root: Path,
        adapter_kwargs: dict[str, Any] | None = None,
        adapter_factory: Callable[..., GeneralizedMujocoAdapter] | None = None,
        repo_root: Path | None = None,
        telemetry_interval_s: float | None = None,
        planner_factory: Callable[[AgentPresetConfig, str], BasePlanner] | None = None,
    ) -> None:
        if telemetry_interval_s is not None and (
            not math.isfinite(telemetry_interval_s) or telemetry_interval_s <= 0
        ):
            raise ValueError("telemetry_interval_s must be finite and positive")
        self.telemetry_interval_s = telemetry_interval_s
        self.results_root = results_root.resolve()
        self.adapter_kwargs = dict(adapter_kwargs or {})
        self.adapter_factory = adapter_factory
        self.planner_factory = planner_factory
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()

    def run(
        self,
        *,
        experiment: str,
        run_id: str,
        presets: tuple[AgentPresetConfig, ...],
        task_ids: tuple[str, ...],
        seeds_by_task: dict[str, tuple[int, ...]],
        budget: BudgetPolicy,
        resume_from: str | None = None,
        dry_run: bool = False,
        max_cases: int | None = None,
        tasks_by_agent: Mapping[str, tuple[str, ...]] | None = None,
        pause_after_case: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        selected_tasks = tasks_by_agent or {}
        cases = [
            (preset, task_id, seed)
            for preset in presets
            for task_id in selected_tasks.get(preset.agent_id, task_ids)
            if task_id in task_ids
            for seed in seeds_by_task.get(task_id, ())
        ][: max_cases or None]
        if dry_run:
            estimated = sum(_estimated_case_cost(p, budget) for p, _, _ in cases)
            return {
                "dry_run": True,
                "experiment": experiment,
                "planned_cases": len(cases),
                "cap_usd": budget.cap_usd,
                "estimated_cost_usd": round(estimated, 4),
                "within_cap": estimated <= budget.cap_usd * budget.guard_fraction,
                "methods": sorted({p.agent_id for p, _, _ in cases}),
                "disk_free_gb": round(shutil.disk_usage(self.repo_root).free / 1e9, 2),
            }
        run_dir = self.results_root / run_id
        cases_dir = run_dir / "cases"
        cases_dir.mkdir(parents=True, exist_ok=True)
        guard = BudgetGuard(budget)
        results: list[EpisodeResultV1] = []
        paused_reason: str | None = None
        reused = 0
        previous_cases = (
            self.results_root / resume_from / "cases" if resume_from is not None else None
        )
        adapter = None
        client = None
        try:
            from bigsmall_harness.envs.generalized_mujoco.adapter import (
                GeneralizedMujocoAdapter,
            )

            factory = self.adapter_factory or GeneralizedMujocoAdapter
            adapter = factory(**self.adapter_kwargs)
            client = InProcessBenchmarkClient(adapter)
            manifest = client.manifest()
            manifest_sha = manifest.canonical_sha256()
            task_map = {task.task_id: task for task in manifest.tasks}
            for index, (preset, task_id, seed) in enumerate(cases, start=1):
                case_id = f"{preset.agent_id}__{task_id}__s{seed}"
                case_dir = cases_dir / case_id
                result_file = case_dir / "result.json"
                provenance = ProvenanceRecord(
                    benchmark=manifest.benchmark,
                    manifest_sha256=manifest_sha,
                    agent_id=preset.agent_id,
                    agent_config_sha256=preset.config_sha256(),
                    clock_domain=preset.clock_domain,
                    transport="inprocess",
                    safety_profile=preset.safety_profile,
                )
                if result_file.is_file():
                    existing = EpisodeResultV1.model_validate_json(
                        result_file.read_text(encoding="utf-8")
                    )
                    if _matches_case(existing, case_id, task_id, seed, provenance):
                        results.append(existing)
                        reused += 1
                        continue
                if previous_cases is not None:
                    previous_file = previous_cases / case_id / "result.json"
                    if previous_file.is_file():
                        raw = previous_file.read_text(encoding="utf-8")
                        previous = EpisodeResultV1.model_validate_json(raw)
                        if _matches_case(previous, case_id, task_id, seed, provenance):
                            case_dir.mkdir(parents=True, exist_ok=True)
                            _publish_json(result_file, raw)
                            results.append(previous)
                            reused += 1
                            continue
                if preset.use_cloud and guard.exhausted:
                    paused_reason = "BUDGET_GUARD_TRIGGERED"
                    break
                if shutil.disk_usage(self.repo_root).free / 1e9 < budget.min_disk_gb:
                    paused_reason = "DISK_BELOW_30GB"
                    break
                adapter.configure_for_agent(
                    camera_policy=preset.camera_policy,
                    moka_overlay=preset.moka_overlay,
                    dynamic_servo=preset.dynamic_servo,
                    safety_shield=preset.enable_safety_shield,
                    enable_ft_shield=preset.enable_ft_shield,
                    enable_compliance=preset.enable_compliance,
                )
                agent = EmbodiedAgent(
                    planner=(
                        _build_planner(preset)
                        if self.planner_factory is None
                        else self.planner_factory(preset, case_id)
                    ),
                    pipeline=_build_pipeline(preset, seed=seed),
                    config=AgentRunConfig(
                        agent_id=preset.agent_id,
                        max_turns=preset.max_turns,
                        keep_recent_turns=preset.keep_recent_turns,
                        max_summary_chars=preset.max_summary_chars,
                        compression_enabled=preset.compression_enabled,
                        enable_edge_feedback=preset.enable_edge_feedback,
                        replan_on_failure=preset.replan_on_failure,
                        local_recovery_enabled=preset.enable_recovery,
                    ),
                )
                with _CaseTelemetrySampler(self.telemetry_interval_s) as sampling:
                    started = time.monotonic()
                    try:
                        record = agent.run_episode(
                            client=client,
                            run_id=run_id,
                            case_id=case_id,
                            task_id=task_id,
                            seed=seed,
                            instruction=task_map[task_id].instructions_by_seed.get(
                                str(seed), task_map[task_id].instruction
                            ),
                            provenance=provenance,
                            trace_dir=case_dir / "trace",
                        )
                    except Exception as exc:  # noqa: BLE001
                        record = EpisodeResultV1(
                            run_id=run_id,
                            case_id=case_id,
                            benchmark=manifest.benchmark,
                            task_id=task_id,
                            seed=seed,
                            status="ERROR",
                            physical_success=False,
                            online_reported_complete=False,
                            score=0.0,
                            provenance=provenance,
                            failure_reason=f"RUNNER_EXCEPTION:{type(exc).__name__}:{exc}",
                        )
                peak = sampling.peak
                cost = (
                    guard.charge(
                        record.prompt_tokens
                        if record.cloud_prompt_tokens is None
                        else record.cloud_prompt_tokens,
                        record.completion_tokens
                        if record.cloud_completion_tokens is None
                        else record.cloud_completion_tokens,
                    )
                    if record.cloud_requests > 0
                    else 0.0
                )
                guard.calls += record.cloud_requests
                record = record.model_copy(
                    update={
                        "estimated_cost_usd": round(cost, 6),
                        "peak_vram_gb": peak.vram_gb,
                        "peak_ram_gb": peak.ram_gb,
                        "cpu_percent": peak.cpu_percent,
                        "provider_version": record.provider_version
                        or ("gpt-6.2-sol" if record.cloud_requests else None),
                    }
                )
                if self.telemetry_interval_s is not None:
                    record = record.model_copy(
                        update={
                            "native_metrics": {
                                **record.native_metrics,
                                "telemetry_interval_s": self.telemetry_interval_s,
                                "telemetry_samples": sampling.samples,
                            }
                        }
                    )
                case_dir.mkdir(parents=True, exist_ok=True)
                _publish_json(result_file, record.model_dump_json(indent=2) + "\n")
                results.append(record)
                print(
                    f"[{index}/{len(cases)}] {case_id} status={record.status} "
                    f"succ={record.physical_success} cloud={record.cloud_requests} "
                    f"tok={record.prompt_tokens + record.completion_tokens} "
                    f"cost=${cost:.4f} wall={time.monotonic() - started:.2f}s",
                    flush=True,
                )
                if pause_after_case is not None:
                    paused_reason = pause_after_case()
                    if paused_reason is not None:
                        break
                errors = sum(1 for item in results if item.status == "ERROR")
                if len(results) >= 20 and errors / len(results) > budget.max_infra_error_rate:
                    paused_reason = "INFRA_ERROR_RATE_ABOVE_5_PERCENT"
                    break
        finally:
            if client is not None:
                client.close()
            if adapter is not None:
                adapter.close()
        telemetry_peak = Telemetry(
            max((record.peak_vram_gb for record in results), default=0.0),
            max((record.peak_ram_gb for record in results), default=0.0),
            max((record.cpu_percent for record in results), default=0.0),
        )
        summary = self._summary(experiment, run_id, results)
        summary.update(
            {
                "paused_reason": paused_reason,
                "reused_cases": reused,
                "budget": guard.ledger(experiment),
                "telemetry_peak": {
                    "peak_vram_gb": telemetry_peak.vram_gb,
                    "peak_ram_gb": telemetry_peak.ram_gb,
                    "cpu_percent": telemetry_peak.cpu_percent,
                },
                "disk_free_gb": round(shutil.disk_usage(self.repo_root).free / 1e9, 2),
                "generated_at": datetime.now(UTC).isoformat(),
            }
        )
        if self.telemetry_interval_s is not None:
            summary["telemetry_interval_s"] = self.telemetry_interval_s
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (run_dir / "cost_ledger.json").write_text(
            json.dumps(guard.ledger(experiment), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        freeze = freeze_directory_sha256(run_dir, output_manifest=run_dir / "FREEZE.sha256.json")
        summary["freeze_file_count"] = freeze["file_count"]
        return summary

    @staticmethod
    def _summary(experiment: str, run_id: str, results: list[EpisodeResultV1]) -> dict[str, Any]:
        total = len(results)
        succeeded = sum(1 for record in results if record.physical_success)

        def strict(record: EpisodeResultV1) -> bool:
            if record.strict_success is not None:
                return record.strict_success
            return (
                record.physical_success
                and not record.safety_violation
                and not bool(record.native_metrics.get("mtl_soft_violation"))
            )

        strict_succeeded = sum(1 for record in results if strict(record))
        by_method: dict[str, list[EpisodeResultV1]] = {}
        for record in results:
            by_method.setdefault(record.provenance.agent_id, []).append(record)
        methods = {}
        for method, records in sorted(by_method.items()):
            n = len(records)
            succ = sum(1 for item in records if item.physical_success)
            strict_succ = sum(1 for item in records if strict(item))
            methods[method] = {
                "cases": n,
                "succeeded": succ,
                "success_rate": round(succ / n, 4) if n else 0.0,
                "strict_succeeded": strict_succ,
                "strict_success_rate": round(strict_succ / n, 4) if n else 0.0,
                "safety_violations": sum(1 for item in records if item.safety_violation),
                "completed_resubmissions": sum(item.completed_resubmissions for item in records),
                "cloud_requests": sum(item.cloud_requests for item in records),
                "tokens": sum(item.prompt_tokens + item.completion_tokens for item in records),
                "cost_usd": round(sum(item.estimated_cost_usd for item in records), 6),
                "mean_eval_rate_tok_s": (
                    round(sum(item.eval_rate_tok_s for item in records) / n, 3) if n else 0.0
                ),
            }
        return {
            "experiment": experiment,
            "run_id": run_id,
            "total_cases": total,
            "succeeded_cases": succeeded,
            "success_rate": round(succeeded / total, 6) if total else 0.0,
            "strict_succeeded_cases": strict_succeeded,
            "strict_success_rate": round(strict_succeeded / total, 6) if total else 0.0,
            "safety_violations": sum(1 for item in results if item.safety_violation),
            "completed_resubmissions": sum(item.completed_resubmissions for item in results),
            "total_cloud_requests": sum(item.cloud_requests for item in results),
            "total_tokens": sum(item.prompt_tokens + item.completion_tokens for item in results),
            "methods": methods,
            "cases": [
                {
                    "case_id": item.case_id,
                    "task_id": item.task_id,
                    "seed": item.seed,
                    "method": item.provenance.agent_id,
                    "status": item.status,
                    "physical_success": item.physical_success,
                    "score": item.score,
                    "cloud_requests": item.cloud_requests,
                    "tokens": item.prompt_tokens + item.completion_tokens,
                    "cost_usd": item.estimated_cost_usd,
                }
                for item in results
            ],
        }


def load_presets(paths: list[Path]) -> tuple[AgentPresetConfig, ...]:
    return tuple(load_agent_preset(path) for path in paths)
