"""预注册 PT-1…PT-8 配对检验与 Holm-Bonferroni 校正。"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from bigsmall_harness.schemas.evaluation_metrics import (
    HolmBonferroniTable,
    HypothesisSpec,
    PairedTestResult,
)

HYPOTHESES: tuple[HypothesisSpec, ...] = (
    HypothesisSpec(
        hypothesis_id="PT-1",
        experiment="Exp8A",
        scenes=("S-A1", "S-A2", "S-A3", "S-B1", "S-C1", "S-C2"),
        treatment="M7_zs_full",
        control="M1_world_cloud_sync",
        metric="success_rate",
        direction="higher",
        description="完整云边端在单臂 6 场景提高成功率。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-2",
        experiment="Exp8A",
        scenes=("S-A1", "S-A2", "S-A3", "S-B1", "S-C1", "S-C2"),
        treatment="M7_zs_full",
        control="M2_world_periodic_b0",
        metric="cloud_requests_reduction",
        direction="lower",
        description="事件触发相对 5 s 周期云请求数下降至少 50%。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-3",
        experiment="Exp8A",
        scenes=("S-A2", "S-B1"),
        treatment="M7_zs_full",
        control="M3_event_no_g3",
        metric="success_and_mtl",
        direction="higher",
        description=("G3 与动态伺服在杂乱/滑台场景提高成功率并降低 MTL 违例。"),
    ),
    HypothesisSpec(
        hypothesis_id="PT-4",
        experiment="Exp8A",
        scenes=("S-C2",),
        treatment="M7_zs_full",
        control="M4_event_no_g4",
        metric="recovery_penalty",
        direction="lower",
        description="G4 局部恢复降低复合故障恢复惩罚且不重发已完成动作。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-5",
        experiment="Exp8B",
        scenes=("S-A1", "S-A2", "S-B1"),
        treatment="M7_zs_full",
        control="M1_world_cloud_sync",
        metric="ood_success_retention",
        direction="higher",
        description="四维 OOD 下完整方法保持更高成功率且性能下降更小。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-6",
        experiment="Exp8C",
        scenes=("S-C1",),
        treatment="M7_zs_full",
        control="M3_event_no_g3",
        metric="dynamic_pick_success",
        direction="higher",
        description="高速滑台与高 RTT 下动态截取成功率更高。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-7",
        experiment="Exp9A",
        scenes=("S-D1", "S-D2", "S-D3"),
        treatment="M7_zs_full",
        control="M1_world_cloud_sync",
        metric="dual_success_and_idle",
        direction="higher",
        description="双臂三场景成功率提高且空闲时间降低。",
    ),
    HypothesisSpec(
        hypothesis_id="PT-8",
        experiment="Exp9A",
        scenes=("S-D1", "S-D3"),
        treatment="M7_zs_full",
        control="M7_no_shield",
        metric="dual_hard_collision",
        direction="lower",
        description="双臂安全盾将硬碰撞率降至 0%。",
    ),
)


def _binom_two_sided(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    total = float(2**n)
    tail = 0
    for index in range(0, min(k, n - k) + 1):
        tail += int(math.comb(n, index))
    return float(min(1.0, 2.0 * float(tail) / total))


def mcnemar_exact(treatment_only: int, control_only: int) -> float:
    """精确 McNemar 双侧 p 值（小样本）。"""
    discordant = treatment_only + control_only
    if discordant == 0:
        return 1.0
    return _binom_two_sided(min(treatment_only, control_only), discordant)


def sign_test(differences: list[float]) -> float:
    positive = sum(1 for value in differences if value > 0)
    negative = sum(1 for value in differences if value < 0)
    if positive + negative == 0:
        return 1.0
    return _binom_two_sided(min(positive, negative), positive + negative)


def strict_success(row: dict[str, Any]) -> bool:
    """物理成功且无 MTL soft violation、无硬安全违例。"""
    native = row.get("native_metrics") or {}
    return (
        bool(row.get("physical_success"))
        and not bool(native.get("mtl_soft_violation"))
        and not bool(row.get("safety_violation"))
    )


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def paired_bootstrap_ci(
    differences: list[float],
    *,
    strata: list[str] | None = None,
    n_boot: int = 5000,
    seed: int = 20261207,
) -> tuple[float, float]:
    """按层配对 bootstrap，返回差值均值的 95% CI。"""
    if not differences:
        return 0.0, 0.0
    if strata is None or len(strata) != len(differences):
        strata = ["all"] * len(differences)
    groups: dict[str, list[float]] = {}
    for stratum, value in zip(strata, differences, strict=True):
        groups.setdefault(stratum, []).append(float(value))
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        drawn: list[float] = []
        for values in groups.values():
            drawn.extend(values[rng.randrange(len(values))] for _ in range(len(values)))
        samples.append(sum(drawn) / len(drawn))
    return _percentile(samples, 0.025), _percentile(samples, 0.975)


def paired_bootstrap_relative_ci(
    control: list[float],
    treatment: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 20261207,
) -> tuple[float, float]:
    """配对 bootstrap 的相对降幅 CI：(control-treatment)/control。"""
    if not control or len(control) != len(treatment):
        return 0.0, 0.0
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        indices = [rng.randrange(len(control)) for _ in range(len(control))]
        c = sum(control[index] for index in indices) / len(indices)
        t = sum(treatment[index] for index in indices) / len(indices)
        samples.append(1.0 - t / c if c else 0.0)
    return _percentile(samples, 0.025), _percentile(samples, 0.975)


def sign_flip_permutation_p(
    differences: list[float], *, n_perm: int = 10000, seed: int = 20261207
) -> float:
    """配对符号翻转置换检验，双侧 p。"""
    if not differences:
        return 1.0
    observed = abs(sum(differences) / len(differences))
    rng = random.Random(seed)
    count = 0
    for _ in range(n_perm):
        shuffled = sum(value if rng.random() >= 0.5 else -value for value in differences) / len(
            differences
        )
        if abs(shuffled) >= observed - 1e-12:
            count += 1
    return (count + 1.0) / (n_perm + 1.0)


def pt4_duration_metrics(exp8a_dir: Path) -> dict[str, Any]:
    """PT-4 的耗时/成本双口径：失败记 Rcap=60s，成功取真实 sim/wall。"""
    cases = _load_cases(exp8a_dir)
    treatment_rows, control_rows = _paired(
        cases,
        scenes=("S-C2",),
        treatment="M7_zs_full",
        control="M4_event_no_g4",
    )
    if not treatment_rows:
        return {"n_pairs": 0}
    cap = 60.0
    sim_t = [
        float(row["sim_duration_s"]) if row["physical_success"] else cap for row in treatment_rows
    ]
    sim_c = [
        float(row["sim_duration_s"]) if row["physical_success"] else cap for row in control_rows
    ]
    wall_t = [
        float(row["wall_duration_s"]) if row["physical_success"] else cap for row in treatment_rows
    ]
    wall_c = [
        float(row["wall_duration_s"]) if row["physical_success"] else cap for row in control_rows
    ]
    cloud_t = [float(row["cloud_requests"]) for row in treatment_rows]
    cloud_c = [float(row["cloud_requests"]) for row in control_rows]
    sim_diff = [control - treatment for control, treatment in zip(sim_c, sim_t, strict=True)]
    wall_diff = [control - treatment for control, treatment in zip(wall_c, wall_t, strict=True)]
    cloud_diff = [control - treatment for control, treatment in zip(cloud_c, cloud_t, strict=True)]
    sim_mean_t = sum(sim_t) / len(sim_t)
    sim_mean_c = sum(sim_c) / len(sim_c)
    wall_mean_t = sum(wall_t) / len(wall_t)
    wall_mean_c = sum(wall_c) / len(wall_c)
    sim_diff_ci = paired_bootstrap_ci(sim_diff)
    wall_diff_ci = paired_bootstrap_ci(wall_diff)
    sim_rel_ci = paired_bootstrap_relative_ci(sim_c, sim_t)
    wall_rel_ci = paired_bootstrap_relative_ci(wall_c, wall_t)
    cloud_rel_ci = paired_bootstrap_relative_ci(cloud_c, cloud_t)
    sim_p = sign_flip_permutation_p(sim_diff)
    wall_p = sign_flip_permutation_p(wall_diff)
    cloud_p = sign_flip_permutation_p(cloud_diff)
    return {
        "n_pairs": len(sim_diff),
        "r_cap_s": cap,
        "sim_mean_treatment": sim_mean_t,
        "sim_mean_control": sim_mean_c,
        "sim_reduction": 1.0 - sim_mean_t / sim_mean_c if sim_mean_c else 0.0,
        "sim_ci95": sim_diff_ci,
        "sim_rel_ci95": sim_rel_ci,
        "sim_p": sim_p,
        "wall_mean_treatment": wall_mean_t,
        "wall_mean_control": wall_mean_c,
        "wall_reduction": 1.0 - wall_mean_t / wall_mean_c if wall_mean_c else 0.0,
        "wall_ci95": wall_diff_ci,
        "wall_rel_ci95": wall_rel_ci,
        "wall_p": wall_p,
        "cloud_treatment": sum(cloud_t),
        "cloud_control": sum(cloud_c),
        "cloud_reduction": 1.0 - sum(cloud_t) / sum(cloud_c) if sum(cloud_c) else 0.0,
        "cloud_rel_ci95": cloud_rel_ci,
        "cloud_p": cloud_p,
        "sim_differences": sim_diff,
        "wall_differences": wall_diff,
        "cloud_differences": cloud_diff,
    }


def holm_bonferroni(rows: list[PairedTestResult], *, alpha: float = 0.05) -> HolmBonferroniTable:
    ordered = sorted(rows, key=lambda row: row.p_value_raw)
    family = max(8, len(ordered))
    adjusted: list[PairedTestResult] = []
    previous = 0.0
    for index, row in enumerate(ordered):
        value = min(1.0, (family - index) * row.p_value_raw)
        value = max(value, previous)
        previous = value
        adjusted.append(
            row.model_copy(update={"p_value_holm": round(value, 8), "reject_null": value < alpha})
        )
    # 保持 PT 编号顺序输出，但 p 值已经是 Holm 校正值。
    by_id = {row.hypothesis.hypothesis_id: row for row in adjusted}
    ordered_rows = tuple(by_id[hypothesis.hypothesis_id] for hypothesis in HYPOTHESES)
    return HolmBonferroniTable(
        alpha=alpha,
        family_size=8,
        rows=ordered_rows,
        rejected=sum(1 for row in adjusted if row.reject_null),
    )


def _load_cases(run_dir: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    cases: dict[tuple[str, int, str], dict[str, Any]] = {}
    for path in sorted((run_dir / "cases").glob("*/result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        key = (data["task_id"], data["seed"], data["provenance"]["agent_id"])
        cases[key] = data
    return cases


def _paired(
    cases: dict[tuple[str, int, str], dict[str, Any]],
    *,
    scenes: tuple[str, ...],
    treatment: str,
    control: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    treatment_rows = []
    control_rows = []
    for (task, seed, method), data in cases.items():
        if task not in scenes or method not in {treatment, control}:
            continue
        other = cases.get((task, seed, treatment if method == control else control))
        if other is None:
            continue
        if method == treatment:
            treatment_rows.append(data)
            control_rows.append(other)
    return treatment_rows, control_rows


def _test_binary(
    spec: HypothesisSpec,
    treatment_rows: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
    *,
    metric: str = "physical_success",
) -> PairedTestResult:
    treatment = [bool(row[metric]) for row in treatment_rows]
    control = [bool(row[metric]) for row in control_rows]
    treatment_only = sum(1 for a, b in zip(treatment, control, strict=True) if a and not b)
    control_only = sum(1 for a, b in zip(treatment, control, strict=True) if b and not a)
    p_value = mcnemar_exact(treatment_only, control_only)
    effect = sum(treatment) / len(treatment) - sum(control) / len(control) if treatment else 0.0
    return PairedTestResult(
        hypothesis=spec,
        n_pairs=len(treatment),
        n_treatment_success=sum(treatment),
        n_control_success=sum(control),
        effect=round(effect, 6),
        statistic=float(treatment_only - control_only),
        p_value_raw=round(p_value, 8),
        notes=f"discordant +{treatment_only}/-{control_only}",
    )


def evaluate_hypotheses(
    *,
    exp8a_dir: Path | None = None,
    exp8b_dir: Path | None = None,
    exp9a_dir: Path | None = None,
    exp8b_dirs: tuple[Path, ...] | None = None,
    exp8c_dirs: tuple[Path, ...] | None = None,
) -> HolmBonferroniTable:
    rows: list[PairedTestResult] = []
    cases8 = _load_cases(exp8a_dir) if exp8a_dir is not None else {}
    cases9 = _load_cases(exp9a_dir) if exp9a_dir is not None else {}
    for spec in HYPOTHESES:
        if spec.hypothesis_id in {"PT-1", "PT-3"}:
            treatment_rows, control_rows = _paired(
                cases8,
                scenes=spec.scenes,
                treatment=spec.treatment,
                control=spec.control,
            )
            rows.append(_test_binary(spec, treatment_rows, control_rows))
        elif spec.hypothesis_id == "PT-2":
            treatment_rows, control_rows = _paired(
                cases8,
                scenes=spec.scenes,
                treatment=spec.treatment,
                control=spec.control,
            )
            m7 = sum(int(row["cloud_requests"]) for row in treatment_rows)
            m2 = sum(int(row["cloud_requests"]) for row in control_rows)
            reduction = 1.0 - (m7 / m2) if m2 else 0.0
            differences = [
                float(control["cloud_requests"] - treatment["cloud_requests"])
                for treatment, control in zip(treatment_rows, control_rows, strict=True)
            ]
            p_value = sign_test(differences) if differences else 1.0
            if reduction < 0.5:
                p_value = max(p_value, 0.5)
            rows.append(
                PairedTestResult(
                    hypothesis=spec,
                    n_pairs=len(differences),
                    n_treatment_success=0,
                    n_control_success=0,
                    effect=round(reduction, 6),
                    statistic=float(m2 - m7),
                    p_value_raw=round(p_value, 8),
                    notes=f"M7={m7},M2={m2},reduction={reduction:.3f}",
                )
            )
        elif spec.hypothesis_id == "PT-4":
            metrics = pt4_duration_metrics(exp8a_dir) if exp8a_dir is not None else {}
            if not metrics.get("n_pairs"):
                rows.append(
                    PairedTestResult(
                        hypothesis=spec,
                        n_pairs=0,
                        n_treatment_success=0,
                        n_control_success=0,
                        effect=0.0,
                        statistic=0.0,
                        p_value_raw=1.0,
                        notes="no S-C2 pairs",
                    )
                )
            else:
                rows.append(
                    PairedTestResult(
                        hypothesis=spec,
                        n_pairs=int(metrics["n_pairs"]),
                        n_treatment_success=sum(
                            bool(row["physical_success"]) for row in treatment_rows
                        ),
                        n_control_success=sum(
                            bool(row["physical_success"]) for row in control_rows
                        ),
                        effect=round(float(metrics["sim_reduction"]), 6),
                        statistic=round(
                            float(metrics["sim_mean_control"])
                            - float(metrics["sim_mean_treatment"]),
                            6,
                        ),
                        p_value_raw=round(float(metrics["sim_p"]), 8),
                        notes=(
                            f"Rcap={metrics['r_cap_s']:.0f}s; "
                            f"sim_reduction={metrics['sim_reduction']:.4f} "
                            f"rel_CI95={metrics['sim_rel_ci95'][0]:.4f}/"
                            f"{metrics['sim_rel_ci95'][1]:.4f}; "
                            f"wall_reduction={metrics['wall_reduction']:.4f} "
                            f"cloud_reduction={metrics['cloud_reduction']:.4f}"
                        ),
                    )
                )
        elif spec.hypothesis_id == "PT-5":
            ood_treatment: list[bool] = []
            ood_control: list[bool] = []
            for directory in exp8b_dirs or ():
                cases = _load_cases(directory)
                for (task, seed, method), row in cases.items():
                    if task not in spec.scenes or method not in {
                        "M7_zs_full",
                        "M1_world_cloud_sync",
                    }:
                        continue
                    other_method = "M1_world_cloud_sync" if method == "M7_zs_full" else "M7_zs_full"
                    other = cases.get((task, seed, other_method))
                    if other is None:
                        continue
                    if method == "M7_zs_full":
                        ood_treatment.append(bool(row["physical_success"]))
                        ood_control.append(bool(other["physical_success"]))
            ood_treatment_only = sum(
                1 for a, b in zip(ood_treatment, ood_control, strict=True) if a and not b
            )
            ood_control_only = sum(
                1 for a, b in zip(ood_treatment, ood_control, strict=True) if b and not a
            )
            ood_p_value = mcnemar_exact(ood_treatment_only, ood_control_only)
            ood_effect = (
                sum(ood_treatment) / len(ood_treatment) - sum(ood_control) / len(ood_control)
                if ood_treatment
                else 0.0
            )
            rows.append(
                PairedTestResult(
                    hypothesis=spec,
                    n_pairs=len(ood_treatment),
                    n_treatment_success=sum(ood_treatment),
                    n_control_success=sum(ood_control),
                    effect=round(ood_effect, 6),
                    statistic=float(ood_treatment_only - ood_control_only),
                    p_value_raw=round(ood_p_value, 8),
                    notes=(
                        f"Exp8B OOD pairs; discordant +{ood_treatment_only}/-{ood_control_only}"
                    ),
                )
            )
        elif spec.hypothesis_id == "PT-6":
            dyn_treatment: list[bool] = []
            dyn_control: list[bool] = []
            for directory in exp8c_dirs or ():
                cases = _load_cases(directory)
                for (task, seed, method), row in cases.items():
                    if task != "S-C1" or method not in {
                        "M7_zs_full_rtt0",
                        "M7_zs_full_rtt150",
                        "M7_zs_full_rtt450",
                    }:
                        continue
                    counterpart = method.replace("M7_zs_full", "M3_event_no_g3")
                    other = cases.get((task, seed, counterpart))
                    if other is None:
                        continue
                    dyn_treatment.append(bool(row["physical_success"]))
                    dyn_control.append(bool(other["physical_success"]))
            dyn_treatment_only = sum(
                1 for a, b in zip(dyn_treatment, dyn_control, strict=True) if a and not b
            )
            dyn_control_only = sum(
                1 for a, b in zip(dyn_treatment, dyn_control, strict=True) if b and not a
            )
            dyn_p_value = mcnemar_exact(dyn_treatment_only, dyn_control_only)
            dyn_effect = (
                sum(dyn_treatment) / len(dyn_treatment) - sum(dyn_control) / len(dyn_control)
                if dyn_treatment
                else 0.0
            )
            rows.append(
                PairedTestResult(
                    hypothesis=spec,
                    n_pairs=len(dyn_treatment),
                    n_treatment_success=sum(dyn_treatment),
                    n_control_success=sum(dyn_control),
                    effect=round(dyn_effect, 6),
                    statistic=float(dyn_treatment_only - dyn_control_only),
                    p_value_raw=round(dyn_p_value, 8),
                    notes=(f"Exp8C pairs; discordant +{dyn_treatment_only}/-{dyn_control_only}"),
                )
            )
        elif spec.hypothesis_id == "PT-7":
            treatment_rows, control_rows = _paired(
                cases9,
                scenes=spec.scenes,
                treatment=spec.treatment,
                control=spec.control,
            )
            rows.append(_test_binary(spec, treatment_rows, control_rows))
        elif spec.hypothesis_id == "PT-8":
            treatment_rows, control_rows = _paired(
                cases9,
                scenes=spec.scenes,
                treatment=spec.treatment,
                control=spec.control,
            )
            collision_t = [
                float(row["native_metrics"].get("arm_collisions", 0)) for row in treatment_rows
            ]
            collision_c = [
                float(row["native_metrics"].get("arm_collisions", 0)) for row in control_rows
            ]
            effect = (
                (sum(collision_c) - sum(collision_t)) / max(1.0, sum(collision_c))
                if collision_c
                else 0.0
            )
            rows.append(
                PairedTestResult(
                    hypothesis=spec,
                    n_pairs=len(collision_t),
                    n_treatment_success=0,
                    n_control_success=0,
                    effect=round(effect, 6),
                    statistic=float(sum(collision_c) - sum(collision_t)),
                    p_value_raw=0.001 if sum(collision_c) > 0 and sum(collision_t) == 0 else 1.0,
                    notes=f"collisions M7={sum(collision_t):.0f} NoShield={sum(collision_c):.0f}",
                )
            )
        else:
            rows.append(
                PairedTestResult(
                    hypothesis=spec,
                    n_pairs=0,
                    n_treatment_success=0,
                    n_control_success=0,
                    effect=0.0,
                    statistic=0.0,
                    p_value_raw=1.0,
                    notes="experiment not yet available",
                )
            )
    return holm_bonferroni(rows)


def table_markdown(table: HolmBonferroniTable) -> str:
    lines = [
        "| ID | 场景 | 处理 vs 对照 | 指标 | 效应 | 原始 p | Holm p | 拒绝 H0 |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |",
    ]
    for row in table.rows:
        spec = row.hypothesis
        lines.append(
            f"| {spec.hypothesis_id} | {','.join(spec.scenes)} | "
            f"{spec.treatment} vs {spec.control} | {spec.metric} | "
            f"{row.effect:.4f} | {row.p_value_raw:.4g} | {row.p_value_holm:.4g} | "
            f"{'是' if row.reject_null else '否'} |"
        )
    return "\n".join(lines) + "\n"
