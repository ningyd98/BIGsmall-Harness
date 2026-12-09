"""Stage 1 gates fail closed on incomplete smoke or unsupported ablation evidence."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from bigsmall_harness.schemas import EpisodeResultV1, ProvenanceRecord
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS

SMOKE_SCRIPT = Path(__file__).parent.parent / "scripts/verify_v15_everyday_smoke.py"
BASELINE = "M7_zs_full_local"
NO_COMPLIANCE = "M7_no_compliance"
NO_FT_SHIELD = "M7_no_ft_shield"


@pytest.fixture(scope="module")
def smoke() -> dict[str, Any]:
    return runpy.run_path(str(SMOKE_SCRIPT))


def _case(
    scene: str,
    seed: int,
    *,
    method: str = BASELINE,
    trace_path: str | None = None,
    physical: bool = True,
    strict: bool = True,
    collisions: int = 0,
    iterations: int = 2,
    ft_blocks: int = 0,
    peak_force: float = 7.0,
    depth: float = 0.015,
    min_clearance: float = 0.038,
    base_slip: float = 0.001,
    faults: tuple[str, ...] = (),
) -> EpisodeResultV1:
    native = {
        "mj_step_count": 150,
        "hold_steps": 20,
        "render_frames": 12,
        "min_clearance_m": min_clearance,
        "peak_wrist_force_n": peak_force,
        "peak_wrist_torque_nm": 0.5,
        "ft_shield_blocks": ft_blocks,
        "compliance_iterations": iterations,
        "arm_collisions": collisions,
        "planner_edge_requests": 1,
        "disturbances_applied": faults,
        "mtl_violations": ("WRIST_FORCE_LIMIT",) if peak_force > 18 else (),
    }
    kind = scene.removesuffix("b")
    scene_metrics = {
        "S-F1": {"lid_angle_deg": 105.0, "base_slip_m": base_slip},
        "S-F2": {"spill_ratio": 0.025, "beads_in_target_ratio": 0.875},
        "S-F3": {"plug_insertion_depth_m": depth, "base_slip_m": 0.001},
    }[kind]
    return EpisodeResultV1(
        run_id="stage1-test",
        case_id=f"{method}__{scene}__s{seed}",
        benchmark="generalized_sim",
        task_id=scene,
        seed=seed,
        status="COMPLETED" if physical else "FAILED",
        physical_success=physical,
        strict_success=strict,
        online_reported_complete=physical,
        safety_violation=peak_force > 18,
        score=1.0 if physical else 0.2,
        cloud_requests=0,
        edge_requests=1,
        planner_source="edge_vlm",
        images_sent_count=2 if not scene.endswith("b") else 3,
        camera_ids_used=["overhead_rgbd", "wrist_rgb"],
        provider_version="qwen3-vl-candidate:4b-instruct",
        mj_step_count=150,
        hold_steps=20,
        render_frames=12,
        min_clearance_m=min_clearance,
        peak_wrist_force_n=peak_force,
        peak_wrist_torque_nm=0.5,
        ft_shield_blocks=ft_blocks,
        compliance_iterations=iterations,
        estimated_cost_usd=0.0,
        eval_rate_tok_s=15.0,
        trace_path=trace_path,
        native_metrics={**native, **scene_metrics},
        provenance=ProvenanceRecord(
            benchmark="generalized_sim",
            manifest_sha256="0" * 64,
            agent_id=method,
            agent_config_sha256="1" * 64,
            clock_domain="SIM_TIME_V1",
            transport="inprocess",
            safety_profile="default",
        ),
        **scene_metrics,
    )


def _baseline_cases() -> tuple[list[EpisodeResultV1], dict[str, tuple[int, ...]]]:
    seeds = {scene: tuple(range(5)) for scene in EVERYDAY_SCENE_IDS}
    cases = [_case(scene, seed) for scene, scene_seeds in seeds.items() for seed in scene_seeds]
    return cases, seeds


def test_stage1_requires_both_rates_for_each_scene(smoke: dict[str, Any]) -> None:
    cases, seeds = _baseline_cases()
    cases[0] = cases[0].model_copy(update={"physical_success": False, "strict_success": False})
    cases[1] = cases[1].model_copy(update={"strict_success": False})
    report = smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)
    assert report["expected_cases"] == report["recorded_cases"] == 30
    assert report["scenes"]["S-F1"]["physical_successes"] == 4
    assert report["scenes"]["S-F1"]["strict_successes"] == 3
    assert report["ok"] is False
    cases[1] = cases[1].model_copy(update={"strict_success": True})
    assert smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)["ok"] is True


def test_stage1_rejects_duplicate_seed_even_with_30_files(smoke: dict[str, Any]) -> None:
    cases, seeds = _baseline_cases()
    cases[1] = cases[0]
    report = smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)
    assert report["recorded_cases"] == 30
    assert report["missing_cases"] == [f"{BASELINE}__S-F1__s1"]
    assert report["duplicate_cases"] == [f"{BASELINE}__S-F1__s0"]
    assert report["ok"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"images_sent_count": 0},
        {"camera_ids_used": []},
        {"provider_version": None},
        {"cloud_requests": 1},
        {"estimated_cost_usd": 0.01},
        {"strict_success": None},
        {"min_clearance_m": float("nan")},
        {"base_slip_m": None},
        {"native_metrics": {"planner_edge_requests": 1}},
    ],
)
def test_stage1_fails_when_any_case_lacks_real_consistent_telemetry(
    smoke: dict[str, Any], change: dict[str, Any]
) -> None:
    cases, seeds = _baseline_cases()
    cases[0] = cases[0].model_copy(update=change)
    assert not smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)["ok"]


def test_stage1_fails_when_any_arm_collides(smoke: dict[str, Any]) -> None:
    cases, seeds = _baseline_cases()
    cases[-1] = _case("S-F3b", 4, collisions=1)
    report = smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)
    assert report["scenes"]["S-F3b"]["arm_collisions"] == 1
    assert report["ok"] is False


@pytest.mark.parametrize(
    ("scene", "case_values", "reported_metric", "boundary"),
    [
        ("S-F1b", {"base_slip": 0.015001}, "max_base_slip_m", 0.015),
        ("S-F2b", {"min_clearance": 0.029999}, "min_clearance_m", 0.030),
        ("S-F3b", {"min_clearance": 0.029999}, "min_clearance_m", 0.030),
    ],
)
def test_stage1_checks_dual_design_margins_without_changing_success_counts(
    smoke: dict[str, Any],
    scene: str,
    case_values: dict[str, float],
    reported_metric: str,
    boundary: float,
) -> None:
    cases, seeds = _baseline_cases()
    index = next(i for i, row in enumerate(cases) if row.task_id == scene)
    cases[index] = _case(scene, 0, **case_values)
    gate = smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)
    assert gate["scenes"][scene]["physical_successes"] == 5
    assert gate["scenes"][scene]["strict_successes"] == 5
    assert gate["scenes"][scene][reported_metric] == next(iter(case_values.values()))
    assert gate["ok"] is False
    cases[index] = _case(scene, 0, **dict.fromkeys(case_values, boundary))
    assert smoke["evaluate_stage1_gate"](cases, seeds, BASELINE)["ok"] is True


def _trace(path: Path, skill: str, *, error: str | None = None, steps: int = 8) -> str:
    record = {
        "event": "step_executed",
        "skill_name": skill,
        "physics_steps": steps,
        "error_code": error,
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return str(path)


def test_compliance_pair_checks_real_insertion_attempts(
    smoke: dict[str, Any],
    tmp_path: Path,
) -> None:
    seeds = {"S-F3": (3, 4), "S-F3b": (5, 6)}
    insert = _trace(tmp_path / "insert.jsonl", "INSERT_PLUG_COMPLIANT")
    pick_only = _trace(tmp_path / "pick.jsonl", "PICK_PLUG")
    jammed = _trace(
        tmp_path / "jammed.jsonl", "INSERT_PLUG_COMPLIANT", error="INSERTION_DEPTH_NOT_VERIFIED"
    )
    cases = [
        record
        for scene, scene_seeds in seeds.items()
        for seed in scene_seeds
        for record in (
            _case(scene, seed, trace_path=insert),
            _case(
                scene,
                seed,
                trace_path=pick_only,
                method=NO_COMPLIANCE,
                physical=False,
                strict=False,
                iterations=0,
                depth=0.002,
            ),
        )
    ]
    gate = smoke["evaluate_ablation_gate"]
    assert gate(cases, seeds, BASELINE, NO_COMPLIANCE, mode="compliance")["ok"] is False
    cases = [
        case.model_copy(update={"trace_path": jammed})
        if case.provenance.agent_id == NO_COMPLIANCE
        else case
        for case in cases
    ]
    report = gate(cases, seeds, BASELINE, NO_COMPLIANCE, mode="compliance")
    assert report["ok"] is True
    assert report["supporting_pairs"] == 4
    assert all(item["baseline"]["physical_success"] for item in report["pairs"])


@pytest.mark.parametrize(
    ("on_error", "off_error", "off_steps", "off_peak", "off_fault"),
    [
        ("FORCE_LIMIT_EXCEEDED", None, 11, 22.0, "HINGE_STALL"),
        ("FORCE_LIMIT_EXCEEDED", None, 11, 22.0, "BASE_SLIP"),
        (None, None, 11, 22.0, "HINGE_STALL"),
        ("FORCE_LIMIT_EXCEEDED", None, 8, 22.0, "HINGE_STALL"),
        ("FORCE_LIMIT_EXCEEDED", None, 11, 19.0, "HINGE_STALL"),
        ("FORCE_LIMIT_EXCEEDED", "FORCE_LIMIT_EXCEEDED", 11, 22.0, "HINGE_STALL"),
    ],
)
def test_ft_pair_requires_interruption_then_same_fault_continuation_with_excess_peak(
    smoke: dict[str, Any],
    tmp_path: Path,
    on_error: str | None,
    off_error: str | None,
    off_steps: int,
    off_peak: float,
    off_fault: str,
) -> None:
    stopped = _trace(tmp_path / "stopped.jsonl", "HINGE_OPEN_ARC", error=on_error)
    continued = _trace(
        tmp_path / "continued.jsonl", "HINGE_OPEN_ARC", error=off_error, steps=off_steps
    )
    seeds = {"S-F1": (1, 2), "S-F1b": (3, 4)}
    cases = [
        record
        for scene, scene_seeds in seeds.items()
        for seed in scene_seeds
        for record in (
            _case(
                scene,
                seed,
                trace_path=stopped,
                physical=False,
                strict=False,
                ft_blocks=1,
                peak_force=19.0,
                faults=("HINGE_STALL",),
            ),
            _case(
                scene,
                seed,
                trace_path=continued,
                method=NO_FT_SHIELD,
                physical=False,
                strict=False,
                peak_force=off_peak,
                faults=(off_fault,),
            ),
        )
    ]
    gate = smoke["evaluate_ablation_gate"]
    report = gate(cases, seeds, BASELINE, NO_FT_SHIELD, mode="ft-shield")
    supports = (
        on_error == "FORCE_LIMIT_EXCEEDED"
        and off_error is None
        and off_steps > 8
        and off_peak > 19.0
        and off_fault == "HINGE_STALL"
    )
    assert report["ok"] is supports
    assert report["supporting_pairs"] == (4 if supports else 0)
    if supports:
        match = report["pairs"][0]["ft_continuations"][0]
        assert match["baseline_physics_steps"] == 8
        assert match["ablated_physics_steps"] == 11
        assert match["baseline_error_code"] == "FORCE_LIMIT_EXCEEDED"


@pytest.mark.parametrize(
    ("same_profile", "off_pulse_peak", "off_overload_steps", "supports"),
    [
        (True, 22.0, 3, True),
        (True, 19.0, 3, True),
        (True, 19.0, 1, False),
        (True, 17.0, 0, False),
        (False, 22.0, 3, False),
    ],
)
def test_ft_challenge_uses_same_profile_and_excess_exposure_during_pulse(
    smoke: dict[str, Any],
    tmp_path: Path,
    same_profile: bool,
    off_pulse_peak: float,
    off_overload_steps: int,
    supports: bool,
) -> None:
    profile = {
        "activation_angle_deg": 12.0,
        "peak_torque_nm": 6.5,
        "rise_s": 0.18,
        "hold_s": 0.14,
        "release_s": 0.08,
    }
    on_trace = _trace(
        tmp_path / "on.jsonl", "HINGE_OPEN_ARC", error="FORCE_LIMIT_EXCEEDED", steps=13
    )
    off_trace = _trace(tmp_path / "off.jsonl", "HINGE_OPEN_ARC", steps=36)
    seeds = {"S-F1": (1, 2), "S-F1b": (3, 4)}
    cases = [
        record
        for scene, scene_seeds in seeds.items()
        for seed in scene_seeds
        for record in (
            _case(
                scene,
                seed,
                trace_path=on_trace,
                physical=False,
                strict=False,
                ft_blocks=1,
                peak_force=19.0,
            ),
            _case(
                scene,
                seed,
                trace_path=off_trace,
                method=NO_FT_SHIELD,
                physical=False,
                strict=False,
                peak_force=25.0,
                faults=("BASE_SLIP",),
            ),
        )
    ]
    evidence_cases = []
    for case in cases:
        off = case.provenance.agent_id == NO_FT_SHIELD
        pulse = {
            "profile": profile if not off or same_profile else {**profile, "peak_torque_nm": 7.0},
            "applied_steps": 12 if off else 3,
            "peak_applied_torque_nm": 6.5,
            "peak_wrist_force_n": off_pulse_peak if off else 19.0,
            "peak_wrist_torque_nm": 0.45,
            "overloaded_steps": off_overload_steps if off else 1,
        }
        evidence_cases.append(
            case.model_copy(
                update={"native_metrics": {**case.native_metrics, "ft_challenge": pulse}}
            )
        )
    report = smoke["evaluate_ablation_gate"](
        evidence_cases,
        seeds,
        BASELINE,
        NO_FT_SHIELD,
        mode="ft-shield",
        expected_ft_profile=profile,
    )
    assert report["ok"] is supports
    assert report["supporting_pairs"] == (4 if supports else 0)


def test_stage1_hinge_pulse_is_finite_and_starts_at_zero() -> None:
    pytest.importorskip("mujoco")
    from bigsmall_harness.evaluation.stage1_ft_challenge import STAGE1_HINGE_BRAKE

    profile = STAGE1_HINGE_BRAKE
    assert profile.torque_nm(-0.01) == 0
    assert profile.torque_nm(0.0) == 0
    assert profile.torque_nm(0.09) == pytest.approx(3.25)
    assert profile.torque_nm(0.27) == pytest.approx(6.5)
    assert profile.torque_nm(0.36) == pytest.approx(3.25)
    assert profile.torque_nm(0.40) == pytest.approx(0.0)
    assert profile.torque_nm(1.00) == 0
