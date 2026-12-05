"""Strict comparability policy refusing apples-to-oranges benchmark comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bigsmall_harness.schemas import EpisodeResultV1


@dataclass(frozen=True)
class ComparisonPolicy:
    require_same_benchmark: bool = True
    require_same_manifest_sha256: bool = True
    require_same_clock_domain: bool = True
    require_same_safety_profile: bool = True
    require_same_task_and_seed: bool = True


@dataclass(frozen=True)
class ComparisonReport:
    comparable: bool
    discrepancies: tuple[str, ...]
    left_case_id: str
    right_case_id: str
    deltas: dict[str, Any]
    policy: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_results(
    left: EpisodeResultV1,
    right: EpisodeResultV1,
    *,
    policy: ComparisonPolicy | None = None,
) -> ComparisonReport:
    pol = policy or ComparisonPolicy()
    discrepancies: list[str] = []

    if pol.require_same_benchmark and left.benchmark != right.benchmark:
        discrepancies.append(f"benchmark mismatch: {left.benchmark!r} vs {right.benchmark!r}")
    if (
        pol.require_same_manifest_sha256
        and left.provenance.manifest_sha256 != right.provenance.manifest_sha256
    ):
        discrepancies.append("manifest_sha256 mismatch")
    if (
        pol.require_same_clock_domain
        and left.provenance.clock_domain != right.provenance.clock_domain
    ):
        discrepancies.append(
            f"clock_domain mismatch: {left.provenance.clock_domain} vs "
            f"{right.provenance.clock_domain}"
        )
    if (
        pol.require_same_safety_profile
        and left.provenance.safety_profile != right.provenance.safety_profile
    ):
        discrepancies.append(
            f"safety_profile mismatch: {left.provenance.safety_profile} vs "
            f"{right.provenance.safety_profile}"
        )
    if pol.require_same_task_and_seed and (left.task_id, left.seed) != (right.task_id, right.seed):
        discrepancies.append(
            f"task/seed mismatch: ({left.task_id}, {left.seed}) vs ({right.task_id}, {right.seed})"
        )

    deltas: dict[str, Any] = {
        "score_delta_right_minus_left": round(right.score - left.score, 6),
        "success_delta_right_minus_left": int(right.physical_success) - int(left.physical_success),
        "cloud_requests_delta_right_minus_left": right.cloud_requests - left.cloud_requests,
        "sim_duration_s_delta_right_minus_left": round(
            right.sim_duration_s - left.sim_duration_s, 6
        ),
        "tokens_delta_right_minus_left": (
            (right.prompt_tokens + right.completion_tokens)
            - (left.prompt_tokens + left.completion_tokens)
        ),
    }
    return ComparisonReport(
        comparable=len(discrepancies) == 0,
        discrepancies=tuple(discrepancies),
        left_case_id=left.case_id,
        right_case_id=right.case_id,
        deltas=deltas,
        policy=asdict(pol),
    )
