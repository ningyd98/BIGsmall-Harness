#!/usr/bin/env python3
"""Run and verify the zero-cloud, paired Exp 12-Local matrix."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from verify_v15_everyday_smoke import (
    _complete_inventory,
    _finite,
    _inventory,
    _read_results,
)

from bigsmall_harness.devtools.dev_runner import freeze_directory_sha256
from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
from bigsmall_harness.evaluation.experiment_runner import (
    BudgetPolicy,
    ExperimentRunner,
    _publish_json,
)
from bigsmall_harness.evaluation.runner import AgentPresetConfig, load_eval_matrix
from bigsmall_harness.schemas import EpisodeResultV1
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS

OLLAMA_MODEL = "qwen3-vl-candidate:4b-instruct"
METHODS = {
    "M7_zs_full_local",
    "M_edge_local",
    "M7_no_ft_shield_local",
    "M7_no_compliance_local",
    "M1_world_cloud_sync_local",
}


def _validate_presets(presets: tuple[AgentPresetConfig, ...]) -> None:
    by_id = {preset.agent_id: preset for preset in presets}
    if len(presets) != len(METHODS) or set(by_id) != METHODS:
        raise ValueError("Exp 12-Local must configure all five methods exactly once")
    for preset in presets:
        if (
            preset.planner_kind != "generalized_scene"
            or preset.use_cloud
            or preset.max_cloud_calls != 0
            or preset.force_plan is not None
            or preset.edge_backend != "ollama"
            or preset.edge_model != OLLAMA_MODEL
            or preset.edge_base_url != "http://127.0.0.1:11434/v1"
            or preset.clock_domain != "SIM_TIME_V1"
            or preset.network_rtt_ms != 150.0
            or preset.network_loss_rate != 0.01
            or not preset.enable_safety_shield
            or preset.enable_ft_shield != (preset.agent_id != "M7_no_ft_shield_local")
            or preset.enable_compliance != (preset.agent_id != "M7_no_compliance_local")
        ):
            raise ValueError(f"Invalid local preset: {preset.agent_id}")
    if by_id["M1_world_cloud_sync_local"].cloud_policy != "every_turn":
        raise ValueError("M1 must plan synchronously on every action turn")


def _summarize_group(cases: list[EpisodeResultV1]) -> dict[str, Any]:
    group: dict[str, Any] = {
        "cases": len(cases),
        "physical_successes": sum(case.physical_success for case in cases),
        "strict_successes": sum(case.strict_success is True for case in cases),
        "mean_peak_wrist_force_n": mean(case.peak_wrist_force_n for case in cases),
        "mean_peak_wrist_torque_nm": mean(case.peak_wrist_torque_nm for case in cases),
        "mean_eval_rate_tok_s": mean(case.eval_rate_tok_s for case in cases),
        "min_eval_rate_tok_s": min(case.eval_rate_tok_s for case in cases),
        "peak_vram_gb": max(case.peak_vram_gb for case in cases),
        "ft_shield_blocks": sum(case.ft_shield_blocks for case in cases),
        "arm_collisions": sum(case.native_metrics.get("arm_collisions", 0) for case in cases),
    }
    for key, output, scale in (
        ("lid_angle_error_deg", "mean_abs_lid_angle_error_deg", 1),
        ("beads_in_target_ratio", "mean_beads_in_target_pct", 100),
        ("spill_ratio", "mean_spill_pct", 100),
        ("plug_insertion_depth_m", "mean_plug_insertion_depth_mm", 1000),
        ("base_slip_m", "mean_base_slip_mm", 1000),
        ("min_clearance_m", "min_dual_arm_clearance_mm", 1000),
    ):
        if key == "min_clearance_m" and not cases[0].task_id.endswith("b"):
            continue
        values = [case.native_metrics.get(key) for case in cases]
        if all(_finite(value) for value in values):
            metric = min(values) if key == "min_clearance_m" else mean(values)
            group[output] = metric * scale
    return group


def _verify_run(
    run_dir: Path,
    seeds: dict[str, tuple[int, ...]],
    presets: tuple[AgentPresetConfig, ...],
    summary: dict[str, Any],
    *,
    manifest_sha: str,
) -> dict[str, Any]:
    cases, unreadable = _read_results(run_dir)
    by_id = {preset.agent_id: preset for preset in presets}
    recorded, gate = _inventory(cases, seeds, tuple(by_id), require_collision_free=False)
    case_errors = gate["case_errors"]
    for case in recorded.values():
        preset = by_id[case.provenance.agent_id]
        metrics = case.native_metrics
        errors: list[str] = []
        if (
            case.run_id != run_dir.name
            or case.provenance.manifest_sha256 != manifest_sha
            or case.provenance.agent_config_sha256 != preset.config_sha256()
            or case.provenance.clock_domain != "SIM_TIME_V1"
            or case.provenance.transport != "inprocess"
        ):
            errors.append("inconsistent run, manifest, config, clock or transport provenance")
        if (
            case.provider_version != OLLAMA_MODEL
            or case.completion_tokens <= 0
            or case.prompt_tokens <= 0
            or metrics.get("edge_wall_s", 0) <= 0
            or metrics.get("world_clock_network_wait_s", 0) <= 0
        ):
            errors.append("missing Ollama usage or simulated network wait")
        if (
            case.peak_vram_gb <= 0
            or case.peak_ram_gb <= 0
            or case.wall_duration_s <= 0
            or metrics.get("telemetry_interval_s") != 1.0
            or type(metrics.get("telemetry_samples")) is not int
            or metrics["telemetry_samples"] < 2
        ):
            errors.append("missing sampled hardware or wall-time telemetry")
        if case.task_id.startswith("S-F1") and not _finite(metrics.get("lid_angle_error_deg")):
            errors.append("missing lid angle error")
        if preset.cloud_policy == "every_turn" and metrics.get("planner_edge_requests", 0) < (
            case.steps_executed
        ):
            errors.append("missing synchronous per-action edge inference")
        trace = run_dir / "cases" / case.case_id / "trace/events.jsonl"
        if not trace.is_file() or trace.stat().st_size == 0:
            errors.append("missing action trace")
        if errors:
            case_errors.setdefault(case.case_id, []).extend(errors)

    groups = {}
    for scene in seeds:
        groups[scene] = {}
        for method in by_id:
            members = [
                case
                for case in recorded.values()
                if case.task_id == scene and case.provenance.agent_id == method
            ]
            if members:
                groups[scene][method] = _summarize_group(members)
    expected = len(presets) * sum(map(len, seeds.values()))
    return {
        **gate,
        "ok": (
            _complete_inventory(gate, expected) and not unreadable and not summary["paused_reason"]
        ),
        "expected_cases": expected,
        "run_id": run_dir.name,
        "manifest_sha256": manifest_sha,
        "unreadable_cases": unreadable,
        "seeds_by_task": seeds,
        "paused_reason": summary["paused_reason"],
        "presets": {key: value.model_dump(mode="json") for key, value in by_id.items()},
        "min_eval_rate_tok_s": min((case.eval_rate_tok_s for case in cases), default=0.0),
        "peak_vram_gb": max((case.peak_vram_gb for case in cases), default=0.0),
        "cost_usd": sum(case.estimated_cost_usd for case in cases),
        "cloud_requests": sum(case.cloud_requests for case in cases),
        "images_sent": sum(case.images_sent_count for case in cases),
        "groups": groups,
    }


@contextmanager
def _matrix_lock(results_root: Path) -> Iterator[None]:
    results_root.mkdir(parents=True, exist_ok=True)
    with (results_root / ".active-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A local matrix is already running in {results_root}") from exc
        yield


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-run", help="resume this run ID in the same results directory")
    parser.add_argument(
        "--qualification", action="store_true", help="check the first seed of each scene"
    )
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["BIGSMALL_VLM_ALLOW_PAID_CALL"] = "false"
    os.environ["REAL_MOTION_DISPATCH_ENABLED"] = "false"
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, (os.environ.get(name), "127.0.0.1")))

    root = Path(__file__).absolute().parent.parent
    spec, presets = load_eval_matrix(root / "configs/matrices/exp12_everyday_local.yaml")
    _validate_presets(presets)
    adapter = GeneralizedMujocoAdapter(**spec.adapter_kwargs)
    try:
        manifest = adapter.manifest()
    finally:
        adapter.close()
    manifest_sha = manifest.canonical_sha256()
    seeds = {
        task.task_id: task.seeds[:10]
        for task in manifest.tasks
        if task.task_id in EVERYDAY_SCENE_IDS
    }
    if (
        spec.benchmark != manifest.benchmark
        or spec.transport != "inprocess"
        or set(spec.tasks) != set(EVERYDAY_SCENE_IDS)
        or set(spec.tasks) != set(seeds)
        or any(len(values) != 10 for values in seeds.values())
        or set(spec.seeds) != {seed for scene_seeds in seeds.values() for seed in scene_seeds}
    ):
        raise ValueError("Matrix must enumerate the six scenes and their first ten manifest seeds")

    label = "exp12_local_qualification" if args.qualification else "exp12_local"
    if args.qualification:
        seeds = {scene: values[:1] for scene, values in seeds.items()}
    results_root = root / "results/v15" / label
    hashes = {preset.agent_id: preset.config_sha256() for preset in presets}
    with nullcontext() if args.dry_run else _matrix_lock(results_root):
        if args.resume_run:
            run_id = args.resume_run
            if not re.fullmatch(rf"{label}-[0-9]{{8}}T[0-9]{{12}}Z", run_id):
                parser.error("--resume-run must be an existing run ID for this matrix")
            resumed = results_root / run_id
            if not resumed.is_dir():
                parser.error(f"Run directory does not exist: {resumed}")
            cases, unreadable = _read_results(resumed)
            if unreadable or any(
                case.run_id != run_id
                or case.provenance.manifest_sha256 != manifest_sha
                or case.provenance.agent_config_sha256 != hashes.get(case.provenance.agent_id)
                for case in cases
            ):
                parser.error("Existing result provenance or JSON does not match this run")
            if cases and not (resumed / "run_inputs.json").is_file():
                parser.error("Existing cases require the original matrix and adapter receipt")
            print(f"Resuming {run_id} with {len(cases)} recorded cases", flush=True)
        else:
            run_id = datetime.now(UTC).strftime(f"{label}-%Y%m%dT%H%M%S%fZ")
        run_dir = results_root / run_id
        if not args.dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            input_path = run_dir / "run_inputs.json"
            inputs = {
                "matrix": spec.model_dump(mode="json"),
                "manifest_sha256": manifest_sha,
                "presets_sha256": hashes,
                "seeds_by_task": {scene: list(values) for scene, values in seeds.items()},
            }
            if input_path.is_file():
                if json.loads(input_path.read_text(encoding="utf-8")) != inputs:
                    parser.error("Recorded case schedule or adapter configuration has changed")
            else:
                _publish_json(input_path, json.dumps(inputs, ensure_ascii=False, indent=2) + "\n")
        summary = ExperimentRunner(
            results_root=results_root,
            repo_root=root,
            adapter_kwargs=spec.adapter_kwargs,
            telemetry_interval_s=1.0,
        ).run(
            experiment=spec.matrix_id,
            run_id=run_id,
            presets=presets,
            task_ids=spec.tasks,
            seeds_by_task=seeds,
            budget=BudgetPolicy(cap_usd=0.0),
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print(json.dumps({**summary, "seeds_by_task": seeds}, ensure_ascii=False, indent=2))
            return 0 if summary["within_cap"] else 1

        gate = _verify_run(run_dir, seeds, presets, summary, manifest_sha=manifest_sha)
        gate_path = run_dir / "exp12_local_gate.json"
        _publish_json(gate_path, json.dumps(gate, indent=2, ensure_ascii=False) + "\n")
        freeze_directory_sha256(run_dir, output_manifest=run_dir / "FREEZE.sha256.json")
        print(gate_path, flush=True)
        return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
