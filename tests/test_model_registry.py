import json
from pathlib import Path

from bigsmall_harness.models.registry import ModelRegistry, markdown_report, pareto_report


def test_registry_loads_profiles(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - {model_id: a, provider: p, model: m, tier: edge, "
        "input_usd_per_1m: 0, output_usd_per_1m: 0}\n"
    )
    registry = ModelRegistry.load(path)
    assert registry.get("a").tier == "edge"


def test_pareto_alignment_and_frontier(tmp_path: Path) -> None:
    for method, success, cost in (
        ("cheap", True, 0.01),
        ("rich", True, 0.02),
        ("bad", False, 0.03),
    ):
        case = tmp_path / method / "cases" / f"{method}__S-A1__s1"
        case.mkdir(parents=True)
        (case / "result.json").write_text(
            json.dumps(
                {
                    "task_id": "S-A1",
                    "seed": 1,
                    "physical_success": success,
                    "estimated_cost_usd": cost,
                    "cloud_requests": 1,
                    "peak_vram_gb": 1.0,
                    "provenance": {"agent_id": method},
                }
            )
        )
    report = pareto_report([tmp_path])
    assert report["intersection_cases"] == 1
    assert any(point["method"] == "cheap" for point in report["frontier"])
    assert "cheap" in markdown_report(report)
