#!/usr/bin/env python3
"""Run the zero-cloud Stage 1 gate or paired everyday ablation smoke tests."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeGuard

from pydantic import ValidationError

from bigsmall_harness.core.safety import SafetyLimits
from bigsmall_harness.evaluation.experiment_runner import BudgetPolicy, ExperimentRunner
from bigsmall_harness.evaluation.runner import AgentPresetConfig, load_agent_preset
from bigsmall_harness.schemas import EpisodeResultV1
from bigsmall_harness.schemas.scene_spec import EVERYDAY_DUAL_SCENE_IDS, EVERYDAY_SCENE_IDS

Ablation = Literal["compliance", "ft-shield"]
SMOKE_SEEDS = 5
MIN_STAGE1_SUCCESSES = 4
MIN_TOKEN_RATE = 8.0
DUAL_DESIGN_CLEARANCE_M = 0.030
DUAL_LAPTOP_DESIGN_SLIP_M = 0.015
SCENE_METRICS = {
    "S-F1": ("lid_angle_deg", "base_slip_m"),
    "S-F2": ("spill_ratio", "beads_in_target_ratio"),
    "S-F3": ("plug_insertion_depth_m", "base_slip_m"),
}
PHYSICS_METRICS = (
    "mj_step_count",
    "hold_steps",
    "render_frames",
    "min_clearance_m",
    "peak_wrist_force_n",
    "peak_wrist_torque_nm",
    "ft_shield_blocks",
    "compliance_iterations",
)
OTHER_REQUIRED_FIELDS = (
    "strict_success",
    "planner_source",
    "images_sent_count",
    "camera_ids_used",
    "provider_version",
    "cloud_requests",
    "estimated_cost_usd",
    "eval_rate_tok_s",
)
ABLATION_SETTINGS: dict[Ablation, tuple[tuple[str, ...], str, str]] = {
    "compliance": (("S-F3", "S-F3b"), "M7_no_compliance", "enable_compliance"),
    "ft-shield": (("S-F1", "S-F1b"), "M7_no_ft_shield", "enable_ft_shield"),
}
LAPTOP_FAULTS = frozenset({"HINGE_STALL", "BASE_SLIP"})
FT_INTERRUPTS = ("FORCE_LIMIT_EXCEEDED", "TORQUE_LIMIT_EXCEEDED")
INSERTION_FAILURES = frozenset(
    {
        "INSERTION_DEPTH_NOT_VERIFIED",
        "INSERTION_JAMMED",
        "POSITION_TOLERANCE_EXCEEDED",
        "FORCE_LIMIT_EXCEEDED",
        "TORQUE_LIMIT_EXCEEDED",
    }
)


def _case_id(agent: str, scene: str, seed: int) -> str:
    return f"{agent}__{scene}__s{seed}"


def _finite(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and -math.inf < value < math.inf
    )


def _zero_cloud(case: EpisodeResultV1) -> bool:
    return (
        case.cloud_requests == 0
        and case.estimated_cost_usd == 0.0
        and case.cloud_prompt_tokens in (0, None)
        and case.cloud_completion_tokens in (0, None)
    )


def _telemetry_errors(case: EpisodeResultV1, *, require_collision_free: bool) -> list[str]:
    scene_metrics = SCENE_METRICS[case.task_id.removesuffix("b")]
    expected = set((*PHYSICS_METRICS, *OTHER_REQUIRED_FIELDS, *scene_metrics))
    errors = [f"missing field: {key}" for key in sorted(expected - case.model_fields_set)]
    metrics = case.native_metrics
    for name in (*PHYSICS_METRICS, *scene_metrics):
        value = getattr(case, name)
        if not _finite(value) or metrics.get(name) != value or not _finite(metrics.get(name)):
            errors.append(f"missing or inconsistent physics metric: {name}")
    if case.mj_step_count <= 0 or case.render_frames <= 0 or case.hold_steps > case.mj_step_count:
        errors.append("invalid simulation step/render counts")
    collisions = metrics.get("arm_collisions")
    if type(collisions) is not int or collisions < 0:
        errors.append("missing or invalid collision count")
    elif require_collision_free and collisions:
        errors.append("arm collision measured")
    if case.strict_success is None or (
        case.strict_success
        and (
            not case.physical_success or not case.online_reported_complete or case.safety_violation
        )
    ):
        errors.append("invalid strict outcome")
    if (
        case.images_sent_count <= 0
        or not case.camera_ids_used
        or not case.provider_version
        or case.planner_source not in {"edge_vlm", "plan_rejected"}
        or type(metrics.get("planner_edge_requests")) is not int
        or metrics["planner_edge_requests"] <= 0
    ):
        errors.append("missing real local vision inference")
    if case.eval_rate_tok_s < MIN_TOKEN_RATE:
        errors.append(f"local token rate below {MIN_TOKEN_RATE:g} tok/s")
    if not _zero_cloud(case):
        errors.append("nonzero cloud usage")
    return errors


def _inventory(
    cases: list[EpisodeResultV1],
    seeds_by_task: dict[str, tuple[int, ...]],
    agents: tuple[str, ...],
    *,
    require_collision_free: bool = True,
) -> tuple[dict[str, EpisodeResultV1], dict[str, Any]]:
    expected = {
        _case_id(agent, scene, seed): (agent, scene, seed)
        for agent in agents
        for scene, seeds in seeds_by_task.items()
        for seed in seeds
    }
    counts = Counter(case.case_id for case in cases)
    recorded: dict[str, EpisodeResultV1] = {}
    errors: dict[str, list[str]] = {}
    for case in cases:
        if case.case_id not in expected or counts[case.case_id] != 1:
            continue
        if expected[case.case_id] != (case.provenance.agent_id, case.task_id, case.seed):
            errors[case.case_id] = ["case identity does not match its method, scene and seed"]
            continue
        recorded[case.case_id] = case
        if issues := _telemetry_errors(case, require_collision_free=require_collision_free):
            errors[case.case_id] = issues
    return recorded, {
        "recorded_cases": len(cases),
        "missing_cases": sorted(expected.keys() - counts.keys()),
        "unexpected_cases": sorted(counts.keys() - expected.keys()),
        "duplicate_cases": sorted(key for key, count in counts.items() if count > 1),
        "case_errors": errors,
        "zero_cloud": all(_zero_cloud(case) for case in cases),
    }


def _complete_inventory(report: dict[str, Any], count: int) -> bool:
    return bool(
        report["recorded_cases"] == count
        and report["zero_cloud"]
        and not any(
            report[key]
            for key in (
                "missing_cases",
                "unexpected_cases",
                "duplicate_cases",
                "case_errors",
            )
        )
    )


def evaluate_stage1_gate(
    cases: list[EpisodeResultV1], seeds_by_task: dict[str, tuple[int, ...]], agent: str
) -> dict[str, Any]:
    recorded, gate = _inventory(cases, seeds_by_task, (agent,))
    scenes: dict[str, dict[str, Any]] = {}
    for scene in EVERYDAY_SCENE_IDS:
        rows = [case for case in recorded.values() if case.task_id == scene]
        for case in rows:
            clearance = case.min_clearance_m
            slip = case.base_slip_m
            if (
                scene in EVERYDAY_DUAL_SCENE_IDS
                and clearance is not None
                and clearance < DUAL_DESIGN_CLEARANCE_M
            ):
                gate["case_errors"].setdefault(case.case_id, []).append(
                    f"dual-arm clearance below {DUAL_DESIGN_CLEARANCE_M:.3f} m"
                )
            if scene == "S-F1b" and slip is not None and slip > DUAL_LAPTOP_DESIGN_SLIP_M:
                gate["case_errors"].setdefault(case.case_id, []).append(
                    f"dual-laptop base slip exceeds {DUAL_LAPTOP_DESIGN_SLIP_M:.3f} m"
                )
        physical = sum(case.physical_success for case in rows)
        strict = sum(case.strict_success is True for case in rows)
        collisions = sum(
            value
            for case in rows
            if type(value := case.native_metrics.get("arm_collisions")) is int
        )
        scenes[scene] = {
            "cases": len(rows),
            "physical_successes": physical,
            "strict_successes": strict,
            "physical_success_rate": physical / SMOKE_SEEDS,
            "strict_success_rate": strict / SMOKE_SEEDS,
            "arm_collisions": collisions,
            "ok": (
                len(rows) == SMOKE_SEEDS
                and physical >= MIN_STAGE1_SUCCESSES
                and strict >= MIN_STAGE1_SUCCESSES
                and not any(row.case_id in gate["case_errors"] for row in rows)
            ),
        }
        if scene in EVERYDAY_DUAL_SCENE_IDS:
            scenes[scene]["min_clearance_m"] = min(
                (
                    gap
                    for case in rows
                    if (gap := case.min_clearance_m) is not None and math.isfinite(gap)
                ),
                default=None,
            )
        if scene == "S-F1b":
            scenes[scene]["max_base_slip_m"] = max(
                (
                    slip
                    for case in rows
                    if (slip := case.base_slip_m) is not None and math.isfinite(slip)
                ),
                default=None,
            )
    expected_cases = len(EVERYDAY_SCENE_IDS) * SMOKE_SEEDS
    return {
        **gate,
        "expected_cases": expected_cases,
        "scenes": scenes,
        "design_limits": {
            "dual_arm_min_clearance_m": DUAL_DESIGN_CLEARANCE_M,
            "S-F1b_max_base_slip_m": DUAL_LAPTOP_DESIGN_SLIP_M,
        },
        "ok": _complete_inventory(gate, expected_cases)
        and all(row["ok"] for row in scenes.values()),
    }


def _physical_events(case: EpisodeResultV1, skill: str) -> list[dict[str, Any]]:
    if case.trace_path is None:
        return []
    try:
        events = [json.loads(line) for line in Path(case.trace_path).read_text().splitlines()]
    except (OSError, ValueError):
        return []
    return [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("event") == "step_executed"
        and event.get("skill_name") == skill
        and type(event.get("physics_steps")) is int
        and event["physics_steps"] > 0
    ]


def _faults(case: EpisodeResultV1) -> set[str]:
    value = case.native_metrics.get("disturbances_applied")
    return (
        {fault for fault in value if isinstance(fault, str)}
        if isinstance(value, (list, tuple))
        else set()
    )


def _excess_wrist_peak(baseline: tuple[float, float], ablated: tuple[float, float]) -> bool:
    limits = SafetyLimits()
    return ablated[0] > max(limits.max_wrist_force_n, baseline[0]) or ablated[1] > max(
        limits.max_wrist_torque_nm, baseline[1]
    )


def _pulse_metrics(
    case: EpisodeResultV1, expected_profile: dict[str, Any]
) -> dict[str, Any] | None:
    data = case.native_metrics.get("ft_challenge")
    if not isinstance(data, dict) or data.get("profile") != expected_profile:
        return None
    applied_steps, overloaded_steps = data.get("applied_steps"), data.get("overloaded_steps")
    if (
        type(applied_steps) is not int
        or applied_steps <= 0
        or type(overloaded_steps) is not int
        or not 0 <= overloaded_steps <= applied_steps
    ):
        return None
    for field, maximum in (
        ("peak_applied_torque_nm", expected_profile["peak_torque_nm"]),
        ("peak_wrist_force_n", case.peak_wrist_force_n),
        ("peak_wrist_torque_nm", case.peak_wrist_torque_nm),
    ):
        value = data.get(field)
        if not _finite(value) or not 0 <= value <= maximum:
            return None
    limits = SafetyLimits()
    peak_overload = (
        data["peak_wrist_force_n"] > limits.max_wrist_force_n
        or data["peak_wrist_torque_nm"] > limits.max_wrist_torque_nm
    )
    if data["peak_applied_torque_nm"] <= 0 or bool(overloaded_steps) != peak_overload:
        return None
    return data


def _ft_continuations(
    baseline: list[dict[str, Any]], ablated: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Use matching attempts so extra retries cannot stand in for continued motion."""
    attempts = zip(baseline, ablated, strict=False)
    return [
        {
            "attempt": attempt,
            "baseline_error_code": on_event["error_code"],
            "baseline_physics_steps": on_event["physics_steps"],
            "ablated_error_code": off_event.get("error_code"),
            "ablated_physics_steps": off_event["physics_steps"],
        }
        for attempt, (on_event, off_event) in enumerate(attempts, start=1)
        if on_event.get("error_code") in FT_INTERRUPTS
        and off_event.get("error_code") not in FT_INTERRUPTS
        and off_event["physics_steps"] > on_event["physics_steps"]
    ]


def _pair_snapshot(case: EpisodeResultV1) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "failure_reason": case.failure_reason,
        "physical_success": case.physical_success,
        "strict_success": case.strict_success,
        "safety_violation": case.safety_violation,
        "peak_wrist_force_n": case.peak_wrist_force_n,
        "peak_wrist_torque_nm": case.peak_wrist_torque_nm,
        "ft_shield_blocks": case.ft_shield_blocks,
        "compliance_iterations": case.compliance_iterations,
        "plug_insertion_depth_m": case.plug_insertion_depth_m,
        "disturbances_applied": sorted(_faults(case)),
    }


def evaluate_ablation_gate(
    cases: list[EpisodeResultV1],
    seeds_by_task: dict[str, tuple[int, ...]],
    baseline: str,
    ablated: str,
    *,
    mode: Ablation,
    expected_ft_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recorded, gate = _inventory(cases, seeds_by_task, (baseline, ablated))
    pulses: dict[str, dict[str, Any]] = {}
    if mode == "ft-shield" and expected_ft_profile is not None:
        for case in recorded.values():
            pulse = _pulse_metrics(case, expected_ft_profile)
            if pulse is None:
                gate["case_errors"].setdefault(case.case_id, []).append(
                    "missing or inconsistent Stage 1 hinge-brake measurements"
                )
            else:
                pulses[case.case_id] = pulse
    skill = "INSERT_PLUG_COMPLIANT" if mode == "compliance" else "HINGE_OPEN_ARC"
    pairs: list[dict[str, Any]] = []
    for scene, seeds in seeds_by_task.items():
        for seed in seeds:
            on = recorded.get(_case_id(baseline, scene, seed))
            off = recorded.get(_case_id(ablated, scene, seed))
            if on is None or off is None:
                pairs.append({"scene": scene, "seed": seed, "complete": False, "supports": False})
                continue
            on_events, off_events = _physical_events(on, skill), _physical_events(off, skill)
            both_executed = bool(on_events and off_events)
            on_faults, off_faults = _faults(on), _faults(off)
            shared_faults = on_faults & off_faults & LAPTOP_FAULTS
            if mode == "compliance":
                supports = (
                    both_executed
                    and on.strict_success is True
                    and not off.physical_success
                    and on.compliance_iterations > 0
                    and off.compliance_iterations == 0
                    and off.plug_insertion_depth_m is not None
                    and off.plug_insertion_depth_m < 0.012
                    and any(event.get("error_code") in INSERTION_FAILURES for event in off_events)
                )
                ft_evidence: dict[str, Any] = {}
            else:
                continued = _ft_continuations(on_events, off_events)
                on_pulse, off_pulse = pulses.get(on.case_id), pulses.get(off.case_id)
                extra_exposure = False
                if expected_ft_profile is None:
                    same_challenge = on_faults == off_faults and bool(shared_faults)
                    higher_peak = _excess_wrist_peak(
                        (on.peak_wrist_force_n, on.peak_wrist_torque_nm),
                        (off.peak_wrist_force_n, off.peak_wrist_torque_nm),
                    )
                else:
                    # Later natural scene faults can differ after the watchdog stops one run.
                    # Only the shared, measured first-attempt pulse establishes the load effect.
                    continued = [item for item in continued if item["attempt"] == 1]
                    same_challenge = on_pulse is not None and off_pulse is not None
                    higher_peak = False
                    if on_pulse is not None and off_pulse is not None:
                        higher_peak = _excess_wrist_peak(
                            (on_pulse["peak_wrist_force_n"], on_pulse["peak_wrist_torque_nm"]),
                            (off_pulse["peak_wrist_force_n"], off_pulse["peak_wrist_torque_nm"]),
                        )
                        extra_exposure = (
                            off_pulse["overloaded_steps"] > on_pulse["overloaded_steps"]
                        )
                supports = (
                    same_challenge
                    and bool(continued)
                    and (higher_peak or extra_exposure)
                    and off.safety_violation
                    and on.ft_shield_blocks > 0
                    and off.ft_shield_blocks == 0
                )
                ft_evidence = {
                    "ft_continuations": continued,
                    "higher_overload_peak": higher_peak,
                    "more_overloaded_pulse_steps": extra_exposure,
                    "baseline_pulse": on_pulse,
                    "ablated_pulse": off_pulse,
                }
            pairs.append(
                {
                    "scene": scene,
                    "seed": seed,
                    "complete": True,
                    "supports": supports,
                    "both_executed_contact_skill": both_executed,
                    "shared_faults": sorted(shared_faults),
                    "baseline": _pair_snapshot(on),
                    "ablated": _pair_snapshot(off),
                    **ft_evidence,
                }
            )
    counts = Counter(pair["scene"] for pair in pairs if pair["supports"])
    expected_pairs = sum(map(len, seeds_by_task.values()))
    evidence = (
        all(counts[scene] > 0 for scene in seeds_by_task) if mode == "compliance" else bool(counts)
    )
    physical_successes = {
        method: sum(
            case.physical_success
            for case in recorded.values()
            if case.provenance.agent_id == method
        )
        for method in (baseline, ablated)
    }
    if mode == "compliance":
        evidence &= physical_successes[baseline] > physical_successes[ablated]
    expected_scenes = ABLATION_SETTINGS[mode][0]
    schedule_complete = set(seeds_by_task) == set(expected_scenes) and all(
        len(seeds) in (2, 3) and len(set(seeds)) == len(seeds) for seeds in seeds_by_task.values()
    )
    return {
        **gate,
        "mode": mode,
        "contact_skill": skill,
        "expected_cases": 2 * expected_pairs,
        "expected_pairs": expected_pairs,
        "supporting_pairs": sum(counts.values()),
        "physical_successes": physical_successes,
        "pairs": pairs,
        "ok": schedule_complete and _complete_inventory(gate, 2 * expected_pairs) and evidence,
    }


def _seed_plan(mode: Ablation | None, count: int) -> dict[str, tuple[int, ...]]:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
    from bigsmall_harness.envs.generalized_mujoco.everyday_geometry import everyday_geometry

    tasks = {task.task_id: task.seeds for task in GeneralizedMujocoAdapter().manifest().tasks}
    scenes = EVERYDAY_SCENE_IDS if mode is None else ABLATION_SETTINGS[mode][0]
    plan: dict[str, tuple[int, ...]] = {}
    for scene in scenes:
        eligible = tasks[scene]
        if mode == "ft-shield":
            # Select the first scheduled fault seeds before seeing any outcomes.
            eligible = tuple(
                seed for seed in eligible if everyday_geometry(scene, seed).settings.disturbance
            )
        plan[scene] = eligible[:count]
        if len(plan[scene]) != count:
            raise RuntimeError(f"{scene} has fewer than {count} eligible seeds")
    return plan


def _read_results(run_dir: Path) -> tuple[list[EpisodeResultV1], dict[str, str]]:
    cases: list[EpisodeResultV1] = []
    unreadable: dict[str, str] = {}
    for path in sorted(run_dir.glob("cases/*/result.json")):
        try:
            cases.append(EpisodeResultV1.model_validate_json(path.read_bytes()))
        except (OSError, ValidationError) as exc:
            unreadable[str(path.relative_to(run_dir))] = str(exc)
    return cases, unreadable


def _run_gate(
    root: Path,
    preset: AgentPresetConfig,
    mode: Ablation | None,
    count: int,
    *,
    dry_run: bool,
) -> bool:
    seeds = _seed_plan(mode, count)
    presets: tuple[AgentPresetConfig, ...] = (preset,)
    if mode is not None:
        _, label, flag = ABLATION_SETTINGS[mode]
        presets += (preset.model_copy(update={"agent_id": label, "method": label, flag: False}),)
    output_type = "stage1_smoke" if mode is None else "stage1_ablation_smoke"
    output = root / "results/v15" / output_type
    label = "v15-stage1" if mode is None else f"v15-stage1-{mode}"
    run_id = datetime.now(UTC).strftime(f"{label}-%Y%m%dT%H%M%S%fZ")
    run_dir = output / run_id
    if not dry_run:
        run_dir.mkdir(parents=True, exist_ok=False)
    adapter_factory = None
    ft_profile = None
    if mode == "ft-shield":
        from bigsmall_harness.evaluation.stage1_ft_challenge import (
            STAGE1_HINGE_BRAKE,
            Stage1HingeBrakeAdapter,
        )

        adapter_factory = Stage1HingeBrakeAdapter
        ft_profile = asdict(STAGE1_HINGE_BRAKE)
    summary = ExperimentRunner(
        results_root=output, repo_root=root, adapter_factory=adapter_factory
    ).run(
        experiment=label,
        run_id=run_id,
        presets=presets,
        task_ids=tuple(seeds),
        seeds_by_task=seeds,
        budget=BudgetPolicy(cap_usd=0.0),
        dry_run=dry_run,
    )
    challenge = {"ft_challenge_profile": ft_profile} if ft_profile is not None else {}
    if dry_run:
        print(
            json.dumps(
                {**summary, **challenge, "seeds_by_task": seeds}, ensure_ascii=False, indent=2
            )
        )
        return bool(summary["within_cap"])

    cases, unreadable = _read_results(run_dir)
    gate = (
        evaluate_stage1_gate(cases, seeds, preset.agent_id)
        if mode is None
        else evaluate_ablation_gate(
            cases,
            seeds,
            preset.agent_id,
            presets[1].agent_id,
            mode=mode,
            expected_ft_profile=ft_profile,
        )
    )
    preset_hashes = {entry.agent_id: entry.config_sha256() for entry in presets}
    provenance_errors = [
        case.case_id
        for case in cases
        if case.run_id != run_id
        or case.provenance.agent_config_sha256 != preset_hashes.get(case.provenance.agent_id)
    ]
    gate.update(challenge)
    gate.update(
        unreadable_cases=unreadable,
        provenance_errors=provenance_errors,
        paused_reason=summary.get("paused_reason"),
        seeds_by_task=seeds,
        agent_configs=[
            {
                "agent_id": entry.agent_id,
                "sha256": preset_hashes[entry.agent_id],
                "enable_ft_shield": entry.enable_ft_shield,
                "enable_compliance": entry.enable_compliance,
                "enable_safety_shield": entry.enable_safety_shield,
            }
            for entry in presets
        ],
    )
    gate["ok"] &= not (unreadable or provenance_errors or gate["paused_reason"])
    report = run_dir / ("stage1_gate.json" if mode is None else "ablation_gate.json")
    report.write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report, flush=True)
    return bool(gate["ok"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", choices=("compliance", "ft-shield", "both"))
    parser.add_argument("--seeds-per-scene", type=int, choices=(2, 3), default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["BIGSMALL_VLM_ALLOW_PAID_CALL"] = "false"
    os.environ["REAL_MOTION_DISPATCH_ENABLED"] = "false"
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, (os.environ.get(name), "127.0.0.1")))
    root = Path(__file__).parent.parent.absolute()
    preset = load_agent_preset(root / "configs/agents/v13_M7_zs_full_local.yaml")
    preset = preset.model_copy(
        update={
            "network_loss_rate": 0.0,
            "max_turns": 18,
            "use_cloud": False,
            "max_cloud_calls": 0,
            "edge_backend": "ollama",
            "edge_base_url": "http://127.0.0.1:11434/v1",
            "enable_safety_shield": True,
            "enable_ft_shield": True,
            "enable_compliance": True,
        }
    )
    modes: tuple[Ablation | None, ...]
    if args.ablation == "both":
        modes = ("compliance", "ft-shield")
    else:
        modes = (args.ablation,)
    count = SMOKE_SEEDS if args.ablation is None else args.seeds_per_scene
    outcomes = [_run_gate(root, preset, mode, count, dry_run=args.dry_run) for mode in modes]
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
