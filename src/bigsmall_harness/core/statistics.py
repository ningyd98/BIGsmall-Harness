"""Statistical helpers: Wilson 95% CI, paired bootstrap CI, and Holm-Bonferroni correction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_val) in enumerate(items):
        candidate = min(1.0, float(p_val) * (m - idx))
        running_max = max(running_max, candidate)
        adjusted[name] = round(running_max, 8)
    return adjusted


def paired_bootstrap_mean_diff(
    treatment: Sequence[float],
    baseline: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261205,
) -> tuple[float, float, float]:
    if len(treatment) != len(baseline) or not treatment:
        raise ValueError("treatment and baseline must be equal non-empty sequences")
    diffs = np.asarray(treatment, dtype=float) - np.asarray(baseline, dtype=float)
    point = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (point, float(lo), float(hi))
