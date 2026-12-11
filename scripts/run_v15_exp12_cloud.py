#!/usr/bin/env python3
"""Run paired Exp 12-Cloud with an input-counted, durable OpenAI budget."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections import Counter
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from typing import Any

import httpx
from verify_v15_everyday_smoke import _read_results, _seed_plan

from bigsmall_harness.devtools.dev_runner import freeze_directory_sha256
from bigsmall_harness.evaluation.everyday_statistics import FT_SCENES
from bigsmall_harness.evaluation.experiment_runner import BudgetPolicy, ExperimentRunner
from bigsmall_harness.evaluation.responses_ledger import (
    HARD_CAP_NUSD,
    MODEL,
    OPENAI_BASE_URL,
    SMOKE_CAP_NUSD,
    SOFT_CAP_NUSD,
    UNSETTLED_REASON,
    USD,
    Phase,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.evaluation.responses_vision import (
    MAX_COUNTED_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    BudgetedResponsesVisionPlanClient,
)
from bigsmall_harness.evaluation.runner import (
    AgentPresetConfig,
    EvalMatrixSpec,
    _build_planner,
    load_eval_matrix,
)
from bigsmall_harness.runtime import BasePlanner
from bigsmall_harness.schemas import EpisodeResultV1
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS

SMOKE_SCENES = ("S-F1", "S-F1b")
LOCAL_ROUTE_PROBE_SCENE = "S-F2"
M7 = "M7_zs_full"
M8 = "M8_adaptive_router"
M1 = "M1_world_cloud_sync"
NO_FT = "M7_no_ft_shield"
METHOD_CAPS = {M7: 2, M8: 1, M1: 12, NO_FT: 2}
type Receipt = dict[str, int | str | None]


def _local_gate(run: Path) -> None:
    gate = json.loads((run / "exp12_local_gate.json").read_text(encoding="utf-8"))
    if (
        gate["ok"] is not True
        or gate["recorded_cases"] != 300
        or gate["expected_cases"] != 300
        or gate["cloud_requests"] != 0
        or gate["cost_usd"] != 0.0
        or gate["min_eval_rate_tok_s"] < 8.0
    ):
        raise ValueError("A verified 300-case zero-cloud Local run is required")


def _verify_design(
    spec: EvalMatrixSpec,
    presets: tuple[AgentPresetConfig, ...],
    seeds: dict[str, tuple[int, ...]],
) -> None:
    by_id = {agent.agent_id: agent for agent in presets}
    if (
        set(by_id) != set(METHOD_CAPS)
        or len(presets) != len(METHOD_CAPS)
        or spec.benchmark != "generalized_sim"
        or spec.transport != "inprocess"
        or set(spec.tasks) != set(EVERYDAY_SCENE_IDS)
        or spec.tasks_by_agent != {NO_FT: FT_SCENES}
        or set(spec.seeds) != {seed for values in seeds.values() for seed in values}
    ):
        raise ValueError("Cloud matrix does not match the paired Exp 12 design")
    for method, preset in by_id.items():
        if (
            not preset.use_cloud
            or preset.planner_kind != "generalized_scene"
            or preset.force_plan is not None
            or preset.cloud_model != MODEL
            or preset.cloud_base_url != OPENAI_BASE_URL
            or preset.cloud_api_key_env != "OPENAI_API_KEY"
            or not preset.require_paid_budget
            or preset.max_cloud_calls != METHOD_CAPS[method]
            or preset.clock_domain != "SIM_TIME_V1"
            or preset.network_rtt_ms != 150.0
            or preset.network_loss_rate != 0.01
            or not preset.enable_safety_shield
            or not preset.enable_compliance
            or preset.enable_ft_shield != (method != NO_FT)
            or preset.adaptive_router != (method == M8)
            or preset.edge_backend != ("ollama" if method == M8 else "rules")
            or (
                method == M8
                and (
                    preset.edge_base_url != "http://127.0.0.1:11434/v1"
                    or preset.edge_model != "qwen3-vl-candidate:4b-instruct"
                    or preset.edge_api_key_env != "OLLAMA_API_KEY"
                )
            )
            or (method == M1 and preset.cloud_policy != "every_turn")
        ):
            raise ValueError(f"Invalid paid preset: {method}")


def _unsettled(receipts: list[Receipt], *, include_deferred: bool = True) -> list[int]:
    return [
        int(request["request_no"] or 0)
        for request in receipts
        if (
            request["charged_nusd"] is None
            and (include_deferred or request.get("deferred_hold_nusd") is None)
        )
        or int(request["charged_nusd"] or 0) > int(request["reserved_nusd"] or 0)
        or int(request["input_tokens"] or 0) > int(request["input_bound"] or 0)
        or int(request["output_tokens"] or 0) > int(request["output_bound"] or 0)
    ]


def _spend(receipts: list[Receipt]) -> int:
    return sum(int(request["charged_nusd"] or 0) for request in receipts)


def _committed_budget(receipts: list[Receipt]) -> int:
    return sum(
        int(
            item["charged_nusd"]
            if item["charged_nusd"] is not None
            else item.get("deferred_hold_nusd") or item["reserved_nusd"]
        )
        for item in receipts
    )


def _provider_totals(receipts: list[Receipt]) -> dict[str, int]:
    return {
        "cloud_requests": len(receipts),
        "cloud_input_tokens": sum(int(item["input_tokens"] or 0) for item in receipts),
        "cloud_output_tokens": sum(int(item["output_tokens"] or 0) for item in receipts),
        "cost_nusd": _spend(receipts),
    }


def _case_tokens(case: EpisodeResultV1, billing: dict[str, int]) -> int:
    return max(case.prompt_tokens, billing["cloud_input_tokens"]) + max(
        case.completion_tokens, billing["cloud_output_tokens"]
    )


def _report(
    run_dir: Path,
    phase: Phase,
    seeds: dict[str, tuple[int, ...]],
    presets: tuple[AgentPresetConfig, ...],
    selectors: dict[str, tuple[str, ...]],
    receipts: list[Receipt],
    paused: str | None,
) -> dict[str, Any]:
    by_id = {preset.agent_id: preset for preset in presets}
    expected = {
        (method, task, seed)
        for method in by_id
        for task in selectors.get(method, tuple(seeds))
        for seed in seeds[task]
    }
    cases, unreadable = _read_results(run_dir)
    keys = Counter((case.provenance.agent_id, case.task_id, case.seed) for case in cases)
    run_receipts = [item for item in receipts if item["run_id"] == run_dir.name]
    per_case: dict[str, list[Receipt]] = {}
    for item in run_receipts:
        per_case.setdefault(str(item["case_id"]), []).append(item)
    billing = {case_id: _provider_totals(requests) for case_id, requests in per_case.items()}
    zero_billing = _provider_totals([])
    matched = set()
    errors = {}
    method_rows: dict[str, list[EpisodeResultV1]] = {name: [] for name in by_id}
    for case in cases:
        method = case.provenance.agent_id
        details = []
        usage = billing.get(case.case_id, zero_billing)
        matched.add(case.case_id)
        if method not in by_id:
            errors[case.case_id] = ["unexpected method"]
            continue
        method_rows[method].append(case)
        route = case.native_metrics.get("adaptive_turns") or []
        if (
            case.run_id != run_dir.name
            or case.provenance.agent_config_sha256 != by_id[method].config_sha256()
            or case.provenance.clock_domain != "SIM_TIME_V1"
        ):
            details.append("inconsistent provenance")
        if (
            case.cloud_requests != usage["cloud_requests"]
            or usage["cloud_requests"] > METHOD_CAPS[method]
            or case.cloud_prompt_tokens != usage["cloud_input_tokens"]
            or case.cloud_completion_tokens != usage["cloud_output_tokens"]
            or round(case.estimated_cost_usd * USD) != usage["cost_nusd"]
        ):
            details.append("case VLM usage does not match billing receipts")
        if case.images_sent_count <= 0 or not case.camera_ids_used or case.strict_success is None:
            details.append("missing image or outcome evidence")
        if method == M8 and (
            not route
            or any(turn["cloud_requests"] != 0 for turn in route if turn["tier"] == "local")
            or sum(turn["cloud_requests"] for turn in route) != case.cloud_requests
        ):
            details.append("adaptive routing and paid usage do not match")
        if phase == "smoke":
            if case.native_metrics.get("parse_errors") != 0 or case.planner_source not in {
                "cloud_vlm",
                "edge_vlm",
            }:
                details.append("smoke did not obtain a validated multimodal plan")
            if method != M8 and not case.cloud_requests:
                details.append("smoke attempted no cloud generation")
            if method == M1 and (
                case.cloud_requests < case.steps_executed
                or case.cloud_requests == METHOD_CAPS[M1]
                or case.status in {"ERROR", "TIMEOUT"}
            ):
                details.append("synchronous smoke did not finish within required call envelope")
        if details:
            errors[case.case_id] = details

    def totals(rows: list[EpisodeResultV1]) -> dict[str, int]:
        provider = _provider_totals(
            [item for case in rows for item in per_case.get(case.case_id, [])]
        )
        return {
            **provider,
            "cases": len(rows),
            "physical_successes": sum(case.physical_success for case in rows),
            "strict_successes": sum(case.strict_success is True for case in rows),
            "total_tokens": sum(
                _case_tokens(case, billing.get(case.case_id, zero_billing)) for case in rows
            ),
            "local_only_cases": sum(
                billing.get(case.case_id, zero_billing)["cloud_requests"] == 0 for case in rows
            ),
            "local_router_cases": sum(
                bool(turns := case.native_metrics.get("adaptive_turns"))
                and all(turn["tier"] == "local" for turn in turns)
                and case.cloud_requests == 0
                for case in rows
            ),
            "local_strict_successes": sum(
                case.cloud_requests == 0 and case.strict_success is True for case in rows
            ),
        }

    method_totals = {name: totals(rows) for name, rows in method_rows.items()}
    missing = sorted(expected - keys.keys())
    unexpected = sorted(keys.keys() - expected)
    duplicates = sorted(key for key, count in keys.items() if count != 1)
    unmatched = sorted(per_case.keys() - matched)
    pending = _unsettled(receipts)
    blocking = _unsettled(receipts, include_deferred=False)
    all_cost = _spend(receipts)
    smoke_cost = _spend([item for item in receipts if item["phase"] == "smoke"])
    committed = _committed_budget(receipts)
    limits_ok = committed <= SOFT_CAP_NUSD < HARD_CAP_NUSD and smoke_cost <= SMOKE_CAP_NUSD
    return {
        "ok": bool(expected)
        and limits_ok
        and not any(
            (paused, missing, unexpected, duplicates, unreadable, errors, blocking, unmatched)
        ),
        "phase": phase,
        "run_id": run_dir.name,
        "cases": len(cases),
        "expected_cases": len(expected),
        "seeds_by_task": seeds,
        "paused_reason": paused,
        "missing": missing,
        "unexpected": unexpected,
        "duplicates": duplicates,
        "unreadable": unreadable,
        "case_errors": errors,
        "unsettled_request_numbers": pending,
        "deferred_request_numbers": sorted(set(pending) - set(blocking)),
        "unmatched_billing_cases": unmatched,
        "provider_billing_by_case": billing,
        "cost_nusd": _spend(run_receipts),
        "smoke_cost_nusd": smoke_cost,
        "cumulative_cost_nusd": all_cost,
        "committed_budget_nusd": committed,
        "methods": method_totals,
        "by_scene": {
            scene: {
                name: totals([case for case in method_rows[name] if case.task_id == scene])
                for name in by_id
                if scene in selectors.get(name, tuple(seeds))
            }
            for scene in seeds
        },
    }


def _summary_with_receipts(
    experiment: str, run_id: str, cases: list[EpisodeResultV1], gate: dict[str, Any]
) -> dict[str, Any]:
    summary = ExperimentRunner._summary(experiment, run_id, cases)
    billing = gate["provider_billing_by_case"]
    zero_billing = _provider_totals([])
    for name, stats in summary["methods"].items():
        usage = gate["methods"][name]
        stats.update(
            cloud_requests=usage["cloud_requests"],
            tokens=usage["total_tokens"],
            cloud_input_tokens=usage["cloud_input_tokens"],
            cloud_output_tokens=usage["cloud_output_tokens"],
            cost_usd=usage["cost_nusd"] / USD,
        )
    cases_by_id = {case.case_id: case for case in cases}
    for row in summary["cases"]:
        case = cases_by_id[row["case_id"]]
        usage = billing.get(case.case_id, zero_billing)
        row.update(
            cloud_requests=usage["cloud_requests"],
            tokens=_case_tokens(case, usage),
            cloud_input_tokens=usage["cloud_input_tokens"],
            cloud_output_tokens=usage["cloud_output_tokens"],
            cost_usd=usage["cost_nusd"] / USD,
        )
    unmatched = [billing[case_id] for case_id in gate["unmatched_billing_cases"]]
    summary.update(
        total_cloud_requests=sum(item["cloud_requests"] for item in billing.values()),
        total_tokens=sum(row["tokens"] for row in summary["cases"])
        + sum(item["cloud_input_tokens"] + item["cloud_output_tokens"] for item in unmatched),
        total_cost_usd=gate["cost_nusd"] / USD,
        unmatched_billing_cases=gate["unmatched_billing_cases"],
    )
    return summary


def _planned_size(smoke: dict[str, Any]) -> tuple[int, dict[int, str]]:
    prices = {
        method: Fraction(smoke["methods"][method]["cost_nusd"], smoke["methods"][method]["cases"])
        for method in (M7, M8, M1)
    }
    per_seed = 6 * sum(prices.values()) + 4 * prices[M7]
    projected = {
        count: smoke["cumulative_cost_nusd"] + count * per_seed for count in (8, 6, 5, 4, 2)
    }
    target = next(
        (
            count
            for count, cap in (
                (8, Fraction(17, 2) * USD),
                (6, 9 * USD),
                (5, SOFT_CAP_NUSD),
                (4, SOFT_CAP_NUSD),
                (2, SOFT_CAP_NUSD),
            )
            if projected[count] <= cap
        ),
        0,
    )
    return target, {count: f"{float(total / USD):.9f}" for count, total in projected.items()}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _archive_resume_checkpoint(run_dir: Path, receipts: list[Receipt]) -> None:
    cases, unreadable = _read_results(run_dir)
    if unreadable:
        raise ValueError("Resolve unreadable existing cases before resuming")
    name = datetime.now(UTC).strftime("checkpoint-%Y%m%dT%H%M%S%fZ")
    checkpoint = run_dir / "checkpoints" / name
    checkpoint.mkdir(parents=True, exist_ok=False)
    for filename in (
        "FREEZE.sha256.json",
        "exp12_cloud_gate.json",
        "provider_requests.json",
        "summary.json",
        "cost_ledger.json",
    ):
        copyfile(run_dir / filename, checkpoint / filename)
    billed = {receipt["case_id"] for receipt in receipts if receipt["run_id"] == run_dir.name}
    blocked = [
        case
        for case in cases
        if case.failure_reason == UNSETTLED_REASON
        and case.case_id not in billed
        and not (
            case.cloud_requests
            or case.edge_requests
            or case.images_sent_count
            or case.steps_executed
        )
    ]
    if blocked:
        archived_cases = checkpoint / "not_dispatched"
        archived_cases.mkdir()
        for case in blocked:
            (run_dir / "cases" / case.case_id).rename(archived_cases / case.case_id)
    _write_json(checkpoint / "undispatched_cases.json", [case.case_id for case in blocked])
    print(
        f"Resuming {run_dir.name} with {len(blocked)} undispatched cases restored to the schedule."
    )


def _verify_local_route(
    root: Path,
    run_dir: Path,
    spec: EvalMatrixSpec,
    preset: AgentPresetConfig,
    seed: int,
    ledger: ResponsesLedger,
) -> dict[str, Any]:
    """Exercise an unchanged M8 preset with real edge vision and no cloud transport."""
    run_id = "m8_local_route_probe"
    blocked = 0

    def reject_cloud(request: httpx.Request) -> httpx.Response:
        nonlocal blocked
        blocked += 1
        raise httpx.ConnectError(
            "Cloud transport is disabled during the local route probe", request=request
        )

    seeds = {LOCAL_ROUTE_PROBE_SCENE: (seed,)}
    with httpx.Client(transport=httpx.MockTransport(reject_cloud)) as local_only_http:

        def planner_factory(agent: AgentPresetConfig, case_id: str) -> BasePlanner:
            return _build_planner(
                agent,
                cloud_client=BudgetedResponsesVisionPlanClient(
                    ledger, http=local_only_http, phase="smoke", run_id=run_id, case_id=case_id
                ),
            )

        runner = ExperimentRunner(
            results_root=run_dir,
            repo_root=root,
            adapter_kwargs=spec.adapter_kwargs,
            telemetry_interval_s=1.0,
            planner_factory=planner_factory,
        )
        result = runner.run(
            experiment=spec.matrix_id,
            run_id=run_id,
            presets=(preset,),
            task_ids=(LOCAL_ROUTE_PROBE_SCENE,),
            seeds_by_task=seeds,
            budget=BudgetPolicy(cap_usd=0.50),
        )

    proof_dir = run_dir / run_id
    proof = _report(
        proof_dir, "smoke", seeds, (preset,), {}, ledger.receipts(), result["paused_reason"]
    )
    proof["blocked_cloud_attempts"] = blocked
    proof["ok"] = proof["ok"] and blocked == 0 and proof["methods"][M8]["local_router_cases"] == 1
    _write_json(proof_dir / "local_route_gate.json", proof)
    freeze_directory_sha256(proof_dir, output_manifest=proof_dir / "FREEZE.sha256.json")
    if not proof["ok"]:
        raise ValueError(f"M8 zero-cloud local route is unverified: {proof_dir}")
    return proof


def _run(
    phase: Phase,
    root: Path,
    local_run: Path,
    smoke_run: Path | None,
    ledger: ResponsesLedger,
    http: httpx.Client,
    resume_run: Path | None = None,
) -> bool:
    matrix_path = root / "configs/matrices/exp12_everyday_cloud.yaml"
    spec, all_presets = load_eval_matrix(matrix_path)
    full = _seed_plan(None, 8)
    _verify_design(spec, all_presets, full)
    selectors = spec.tasks_by_agent
    task_ids = spec.tasks
    label = "exp12_cloud"
    projection = {}
    receipts = ledger.receipts()
    if _unsettled(receipts, include_deferred=False):
        raise ValueError("Reconcile unsettled usage before dispatching further paid requests")
    smoke = None
    resume_gate = None
    smoke_presets = tuple(preset for preset in all_presets if preset.agent_id != NO_FT)
    if phase == "smoke":
        label += "_smoke"
        presets = smoke_presets
        selectors = {}
        task_ids = SMOKE_SCENES
        target = 1
    else:
        if smoke_run is None:
            raise ValueError("Formal cloud evaluation requires the verified smoke run")
        pilot = json.loads((smoke_run / "exp12_cloud_gate.json").read_text(encoding="utf-8"))
        if pilot["phase"] != "smoke" or not any(
            item["phase"] == "smoke" and item["run_id"] == smoke_run.name for item in receipts
        ):
            raise ValueError("Smoke gate is absent from the current experiment ledger")
        smoke = _report(
            smoke_run,
            "smoke",
            {scene: full[scene][:1] for scene in SMOKE_SCENES},
            smoke_presets,
            {},
            receipts,
            pilot["paused_reason"],
        )
        if not smoke["ok"] or smoke["cases"] != 6:
            raise ValueError("Formal cloud evaluation requires all six verified smoke cases")
        if resume_run is None:
            target, projection = _planned_size(smoke)
        else:
            resume_gate = json.loads(
                (resume_run / "exp12_cloud_gate.json").read_text(encoding="utf-8")
            )
            if (
                resume_run.parent != root / "results/v15" / label
                or resume_gate["phase"] != "formal"
                or resume_gate["run_id"] != resume_run.name
                or resume_gate["local_run"] != str(local_run)
                or resume_gate["cloud_smoke_run"] != str(smoke_run)
                or resume_gate["ok"]
            ):
                raise ValueError("Resume requires the same incomplete formal evaluation")
            target = resume_gate["planned_k"]
            projection = {
                int(key): value for key, value in resume_gate["projected_cost_usd"].items()
            }
        if not target:
            raise ValueError("No complete pilot-sized paired batch fits the remaining budget")
        presets = all_presets

    results_root = root / "results/v15" / label
    run_id = (
        resume_run.name if resume_run else datetime.now(UTC).strftime(f"{label}-%Y%m%dT%H%M%S%fZ")
    )
    run_dir = results_root / run_id

    local_route_probe = None
    if resume_gate is not None:
        _archive_resume_checkpoint(run_dir, receipts)
        local_route_probe = resume_gate["m8_local_route_probe"]
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    if smoke is not None and resume_gate is None:
        _write_json(run_dir / "smoke_verification.json", smoke)
        if not smoke["methods"][M8]["local_router_cases"]:
            # These smoke seeds may route to cloud. Verify the separate local invariant
            # with the first scheduled S-F2 seed, whose online preflight routes locally.
            probe = _verify_local_route(
                root,
                run_dir,
                spec,
                next(preset for preset in smoke_presets if preset.agent_id == M8),
                full[LOCAL_ROUTE_PROBE_SCENE][0],
                ledger,
            )
            local_route_probe = {
                "result": "m8_local_route_probe/local_route_gate.json",
                "seeds_by_task": probe["seeds_by_task"],
                "cloud_requests": probe["methods"][M8]["cloud_requests"],
                "blocked_cloud_attempts": probe["blocked_cloud_attempts"],
            }
        print(
            f"Verified six smoke cases and M8 local routing. Paired K={target}; "
            f"projected cumulative cost ${projection[target]}.",
            flush=True,
        )

    def planner_factory(preset: AgentPresetConfig, case_id: str) -> BasePlanner:
        client = BudgetedResponsesVisionPlanClient(
            ledger,
            http=http,
            phase=phase,
            run_id=run_id,
            case_id=case_id,
        )
        return _build_planner(preset, cloud_client=client)

    runner = ExperimentRunner(
        results_root=results_root,
        repo_root=root,
        adapter_kwargs=spec.adapter_kwargs,
        telemetry_interval_s=1.0,
        planner_factory=planner_factory,
    )
    budget = BudgetPolicy(
        cap_usd=(SMOKE_CAP_NUSD if phase == "smoke" else HARD_CAP_NUSD) / USD,
        prompt_usd_per_1k=0.002,
        completion_usd_per_1k=0.010,
        guard_fraction=1.0 if phase == "smoke" else 0.95,
    )
    offset = 0
    completed_offset = 0
    paused = None
    budget_limited = False
    blocks = (1,) if phase == "smoke" else (2,) * (target // 2) + (1,) * (target % 2)

    def pause_on_unresolved_charge() -> str | None:
        return (
            "UNRESOLVED_PROVIDER_CHARGE"
            if _unsettled(ledger.receipts(), include_deferred=False)
            else None
        )

    for count in blocks:
        if phase == "formal":
            max_requests = count * sum(
                agent.max_cloud_calls * len(selectors.get(agent.agent_id, task_ids))
                for agent in presets
            )
            reserved = max_requests * token_cost_nusd(
                MAX_COUNTED_INPUT_TOKENS + 128, MAX_OUTPUT_TOKENS
            )
            if _committed_budget(ledger.receipts()) + reserved > SOFT_CAP_NUSD:
                budget_limited = True
                break
        result = runner.run(
            experiment=spec.matrix_id,
            run_id=run_id,
            presets=presets,
            task_ids=task_ids,
            seeds_by_task={task: full[task][offset : offset + count] for task in task_ids},
            budget=budget,
            tasks_by_agent=selectors,
            pause_after_case=pause_on_unresolved_charge,
        )
        offset += count
        paused = result["paused_reason"]
        if paused:
            break
        completed_offset = offset

    seeds = {task: full[task][:offset] for task in task_ids}
    receipts = ledger.receipts()
    gate = _report(run_dir, phase, seeds, presets, selectors, receipts, paused)
    gate.update(
        planned_k=target,
        actual_k=completed_offset,
        scheduled_k=offset,
        budget_limited=budget_limited,
        projected_cost_usd=projection,
        local_run=str(local_run),
        cloud_smoke_run=str(smoke_run) if smoke_run else None,
        m8_local_route_probe=local_route_probe,
    )
    if offset == 0:
        gate["ok"] = False
    _write_json(run_dir / "exp12_cloud_gate.json", gate)
    _write_json(run_dir / "provider_requests.json", receipts)
    cases, _ = _read_results(run_dir)
    summary = _summary_with_receipts(spec.matrix_id, run_id, cases, gate)
    _write_json(run_dir / "summary.json", summary)
    _write_json(
        run_dir / "cost_ledger.json",
        {
            "hard_cap_nusd": HARD_CAP_NUSD,
            "soft_cap_nusd": SOFT_CAP_NUSD,
            "smoke_cap_nusd": SMOKE_CAP_NUSD,
            "run_cost_nusd": gate["cost_nusd"],
            "cumulative_cost_nusd": gate["cumulative_cost_nusd"],
            "worst_case_excluding_unverified_provider_tariffs_nusd": _committed_budget(receipts),
        },
    )
    freeze_directory_sha256(run_dir, output_manifest=run_dir / "FREEZE.sha256.json")
    print(run_dir / "exp12_cloud_gate.json", flush=True)
    return bool(gate["ok"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("smoke", "formal"))
    parser.add_argument("--local-run", required=True, type=Path)
    parser.add_argument("--smoke-run", type=Path)
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--defer-unsettled", action="append", type=int, default=[])
    args = parser.parse_args()
    if os.environ.get("BIGSMALL_VLM_ALLOW_PAID_CALL") != "true":
        parser.error("Set BIGSMALL_VLM_ALLOW_PAID_CALL=true for this paid evaluation")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("OPENAI_API_KEY is not available in the execution environment")
    if (args.resume_run and args.phase != "formal") or (
        args.defer_unsettled and not args.resume_run
    ):
        parser.error("Deferred charges require a resumed formal run")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["REAL_MOTION_DISPATCH_ENABLED"] = "false"
    os.environ.pop("BIGSMALL_ALLOW_REAL_HARDWARE", None)
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, (os.environ.get(name), "127.0.0.1")))

    root = Path(__file__).absolute().parent.parent
    local_run = args.local_run.absolute()
    _local_gate(local_run)
    ledger_dir = root / "results/v15"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with (
        (ledger_dir / "exp12_cloud.lock").open("a") as lock,
        httpx.Client(timeout=60.0, trust_env=False, follow_redirects=False) as http,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = ResponsesLedger(ledger_dir / "exp12_cloud_budget.sqlite3")
        smoke = args.smoke_run.absolute() if args.smoke_run else None
        resume = args.resume_run.absolute() if args.resume_run else None
        for request_no in args.defer_unsettled:
            if resume is None or not any(
                item["request_no"] == request_no and item["run_id"] == resume.name
                for item in ledger.receipts()
            ):
                parser.error("Deferred request is outside the resumed formal run")
            hold = ledger.defer_formal_charge(request_no)
            print(f"Request {request_no} remains unconfirmed; reserved ${hold / USD:.6f}.")
        return 0 if _run(args.phase, root, local_run, smoke, ledger, http, resume) else 1


if __name__ == "__main__":
    raise SystemExit(main())
