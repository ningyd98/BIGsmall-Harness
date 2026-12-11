"""Scene-stratified paired comparisons for the separate Exp 12 cohorts."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any, Literal

from bigsmall_harness.core.statistics import holm_adjust
from bigsmall_harness.evaluation.hypotheses import (
    mcnemar_exact,
    paired_bootstrap_ci,
    sign_flip_permutation_p,
)
from bigsmall_harness.schemas import EpisodeResultV1
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS

FT_SCENES = ("S-F1", "S-F1b", "S-F3", "S-F3b")
INSERTION_SCENES = ("S-F3", "S-F3b")
type Value = Callable[[EpisodeResultV1], float]
type CaseKey = tuple[str, int, str]


@dataclass(frozen=True)
class Comparison:
    endpoint: str
    positive_method: str
    negative_method: str
    scenes: tuple[str, ...]
    unit: Literal["pp", "s", "USD"]
    value: Value


def _overload(case: EpisodeResultV1) -> float:
    return float(case.peak_wrist_force_n > 18.0 or case.peak_wrist_torque_nm > 3.5)


def _physical(case: EpisodeResultV1) -> float:
    return float(case.physical_success)


def _strict(case: EpisodeResultV1) -> float:
    if case.strict_success is None:
        raise ValueError(f"Missing strict outcome: {case.case_id}")
    return float(case.strict_success)


def _planning_wait(case: EpisodeResultV1) -> float:
    return float(case.native_metrics["world_clock_network_wait_s"]) + float(
        case.native_metrics["world_clock_inference_wait_s"]
    )


def _charge(case: EpisodeResultV1) -> float:
    return case.estimated_cost_usd


def _compare(indexed: dict[CaseKey, EpisodeResultV1], comparison: Comparison) -> dict[str, Any]:
    differences: list[float] = []
    strata: list[str] = []
    paired_seeds: dict[str, list[int]] = {}
    high, low = comparison.positive_method, comparison.negative_method
    for scene in comparison.scenes:
        high_seeds = {seed for task, seed, method in indexed if task == scene and method == high}
        low_seeds = {seed for task, seed, method in indexed if task == scene and method == low}
        if not high_seeds or high_seeds != low_seeds:
            raise ValueError(f"Incomplete {comparison.endpoint} pairing for {scene}/{high}/{low}")
        paired_seeds[scene] = sorted(high_seeds)
        for seed in paired_seeds[scene]:
            high_value = comparison.value(indexed[(scene, seed, high)])
            low_value = comparison.value(indexed[(scene, seed, low)])
            differences.append(high_value - low_value)
            strata.append(scene)
    scale = 100 if comparison.unit == "pp" else 1
    positive_pairs = sum(value > 0 for value in differences)
    negative_pairs = sum(value < 0 for value in differences)
    if comparison.unit == "pp":
        p = mcnemar_exact(positive_pairs, negative_pairs)
        test = "exact McNemar"
    else:
        p = sign_flip_permutation_p(differences, n_perm=100_000)
        test = "paired sign-flip permutation"
    low_ci, high_ci = paired_bootstrap_ci(differences, strata=strata, n_boot=10_000)
    return {
        "endpoint": comparison.endpoint,
        "positive_method": high,
        "negative_method": low,
        "unit": comparison.unit,
        "pairs": len(differences),
        "paired_seeds": paired_seeds,
        "positive_pairs": positive_pairs,
        "negative_pairs": negative_pairs,
        "effect": scale * mean(differences),
        "ci95": [scale * low_ci, scale * high_ci],
        "p_raw": p,
        "test": test,
    }


def analyze_everyday_pairs(
    cases: Sequence[EpisodeResultV1],
    *,
    cohort: Literal["local", "cloud"],
    unconfirmed_cost_cases: Collection[str] = (),
) -> dict[str, Any]:
    """Positive effects favor the stated physical, time or cost hypothesis."""
    indexed = {(case.task_id, case.seed, case.provenance.agent_id): case for case in cases}
    if len(indexed) != len(cases):
        raise ValueError(f"Duplicate case identities in {cohort}")
    if not cases:
        raise ValueError(f"No {cohort} rows provided")
    suffix = "_local" if cohort == "local" else ""
    m7 = f"M7_zs_full{suffix}"
    m1 = f"M1_world_cloud_sync{suffix}"
    comparisons = [
        Comparison(
            "PT-9/overload",
            f"M7_no_ft_shield{suffix}",
            m7,
            FT_SCENES,
            "pp",
            _overload,
        ),
        Comparison("PT-11/M7-wait", m1, m7, EVERYDAY_SCENE_IDS, "s", _planning_wait),
        Comparison("PT-11/M7-strict", m7, m1, EVERYDAY_SCENE_IDS, "pp", _strict),
    ]
    if cohort == "local":
        comparisons.append(
            Comparison(
                "PT-10/insertion",
                m7,
                "M7_no_compliance_local",
                INSERTION_SCENES,
                "pp",
                _physical,
            )
        )
        unavailable = {
            "PT-11/M8-cost": "本地五组费用均为零，矩阵未设 M8。",
        }
    else:
        router = "M8_adaptive_router"
        has_unconfirmed_cost = any(
            case.case_id in unconfirmed_cost_cases and case.provenance.agent_id in (m1, router)
            for case in cases
        )
        cost_endpoint = "PT-11/M8-settled-cost" if has_unconfirmed_cost else "PT-11/M8-cost"
        comparisons.extend(
            (
                Comparison("PT-11/M8-wait", m1, router, EVERYDAY_SCENE_IDS, "s", _planning_wait),
                Comparison("PT-11/M8-strict", router, m1, EVERYDAY_SCENE_IDS, "pp", _strict),
                Comparison(cost_endpoint, m1, router, EVERYDAY_SCENE_IDS, "USD", _charge),
            )
        )
        unavailable = {
            "PT-10/insertion": "真云矩阵未设置禁用柔顺的配对组。",
        }
        if has_unconfirmed_cost:
            unavailable["PT-11/M8-cost"] = "配对组存在未核销请求，已核销成本另列。"
    rows = [_compare(indexed, comparison) for comparison in comparisons]
    adjusted = holm_adjust({row["endpoint"]: row["p_raw"] for row in rows})
    for row in rows:
        row["p_holm"] = adjusted[row["endpoint"]]
        row["supported"] = row["p_holm"] < 0.05 and row["effect"] > 0
    return {
        "cohort": cohort,
        "family_size": len(rows),
        "results": sorted(rows, key=lambda row: row["endpoint"]),
        "unavailable": unavailable,
    }
