"""Multi-provider model registry and same-denominator Pareto reporting."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    provider: str
    model: str
    tier: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    image_tokens: int = 0
    peak_vram_gb: float = 0.0
    eval_rate_tok_s: float = 0.0
    local: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    def __init__(self, profiles: list[ModelProfile]) -> None:
        self.profiles = tuple(profiles)
        self._by_id = {profile.model_id: profile for profile in profiles}
        if len(self._by_id) != len(self.profiles):
            raise ValueError("model_id 必须唯一")

    @classmethod
    def load(cls, path: Path) -> ModelRegistry:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        profiles = [
            ModelProfile(**item) for item in raw.get("models", []) if isinstance(item, dict)
        ]
        return cls(profiles)

    def get(self, model_id: str) -> ModelProfile:
        return self._by_id[model_id]

    def with_tags(self, tag: str) -> tuple[ModelProfile, ...]:
        return tuple(profile for profile in self.profiles if profile.metadata.get("tag") == tag)


@dataclass(frozen=True)
class ParetoPoint:
    method: str
    success: int
    cases: int
    success_rate: float
    mean_cost_usd: float
    cloud_requests: int
    mean_peak_vram_gb: float

    @property
    def dominated(self) -> bool:
        return False


def _same_denominator(
    records: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> tuple[set[tuple[str, int]], dict[str, int]]:
    keys = [set(cases) for cases in records.values() if cases]
    intersection = set.intersection(*keys) if keys else set()
    coverage = {method: len(cases) for method, cases in records.items()}
    return intersection, coverage


def pareto_report(paths: list[Path]) -> dict[str, Any]:
    records: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for path in paths:
        root = path if path.is_dir() else path.parent
        for result_path in sorted(root.glob("**/cases/*/result.json")):
            data = json.loads(result_path.read_text(encoding="utf-8"))
            method = str(data.get("provenance", {}).get("agent_id", "unknown"))
            records[method][(str(data["task_id"]), int(data["seed"]))] = data
    keys, coverage = _same_denominator(records)
    points: list[ParetoPoint] = []
    for method, cases in sorted(records.items()):
        selected = [cases[key] for key in keys if key in cases]
        if not selected:
            continue
        n = len(selected)
        success = sum(bool(row.get("physical_success")) for row in selected)
        cost = sum(float(row.get("estimated_cost_usd", 0.0)) for row in selected)
        cloud = sum(int(row.get("cloud_requests", 0)) for row in selected)
        vram = sum(float(row.get("peak_vram_gb", 0.0)) for row in selected) / n
        points.append(
            ParetoPoint(
                method=method,
                cases=n,
                success=success,
                success_rate=success / n,
                mean_cost_usd=cost / n,
                cloud_requests=cloud,
                mean_peak_vram_gb=vram,
            )
        )
    frontier: list[ParetoPoint] = []
    for point in points:
        dominated = any(
            other.method != point.method
            and other.success_rate >= point.success_rate
            and other.mean_cost_usd <= point.mean_cost_usd
            and (
                other.success_rate > point.success_rate or other.mean_cost_usd < point.mean_cost_usd
            )
            for other in points
        )
        if not dominated:
            frontier.append(point)
    return {
        "intersection_cases": len(keys),
        "coverage": coverage,
        "denominator_aligned": len({item.cases for item in points}) <= 1,
        "warning": None
        if len({item.cases for item in points}) <= 1
        else "methods have unequal coverage; only intersection is reported",
        "points": [point.__dict__ for point in points],
        "frontier": [point.__dict__ for point in frontier],
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "| Method | Cases | SR | $/Episode | Cloud | VRAM GB | Pareto |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    frontier = {item["method"] for item in report["frontier"]}
    for point in sorted(report["points"], key=lambda item: item["mean_cost_usd"]):
        lines.append(
            f"| `{point['method']}` | {point['cases']} | {point['success_rate'] * 100:.1f}% | "
            f"{point['mean_cost_usd']:.4f} | {point['cloud_requests']} | "
            f"{point['mean_peak_vram_gb']:.2f} | {'★' if point['method'] in frontier else ''} |"
        )
    return "\n".join(lines) + "\n"
