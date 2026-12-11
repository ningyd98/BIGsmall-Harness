"""Stage 4：v1.3 Studio API、方法规划器与 Holm-Bonferroni 统计。"""

from __future__ import annotations

import os
from contextlib import closing

from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest  # noqa: E402

pytest.importorskip("mujoco")

from bigsmall_harness.evaluation.hypotheses import (  # noqa: E402
    HYPOTHESES,
    holm_bonferroni,
    mcnemar_exact,
)
from bigsmall_harness.runtime.generalized_planner import MethodScenePlanner  # noqa: E402
from bigsmall_harness.schemas import ObservationPayload  # noqa: E402
from bigsmall_harness.schemas.evaluation_metrics import PairedTestResult  # noqa: E402
from bigsmall_harness.studio.v13_console import register_v13_routes  # noqa: E402


def test_v13_studio_routes_reset_camera_step_evaluate() -> None:
    app = FastAPI()
    with closing(register_v13_routes(app)), TestClient(app) as client:
        catalog = client.get("/api/v13/scenes")
        assert catalog.status_code == 200
        assert sum(not scene.get("everyday") for scene in catalog.json()["scenes"]) == 9
        reset = client.post(
            "/api/v13/reset",
            json={"scene_id": "S-A1", "seed": 2026128100, "ood_mode": "none"},
        )
        assert reset.status_code == 200
        state = reset.json()
        assert state["scene_id"] == "S-A1"
        assert len(state["cameras"]) == 2
        camera = client.get("/api/v13/camera/overhead_rgbd.png")
        assert camera.status_code == 200
        assert camera.content.startswith(b"\x89PNG")
        step = client.post("/api/v13/step", json={"skill": "SCAN", "params": {}})
        assert step.status_code == 200
        assert step.json()["last_result"]["accepted"] is True
        evaluation = client.post("/api/v13/evaluate")
        assert evaluation.status_code == 200
        assert "physical_success" in evaluation.json()


def test_method_planner_abstains_on_a3b_and_plans_a1() -> None:
    observation = ObservationPayload(
        observation_id="obs",
        episode_id="ep",
        step_index=0,
        sim_time_s=0.0,
        wall_time_s=0.0,
        context_hash="ctx",
        metadata={"scene_id": "S-A3", "scene_variant": "S-A3b"},
    )
    planner = MethodScenePlanner(method="M_edge_local", use_cloud=False)
    proposal = planner.propose(
        instruction="不要动红块",
        observation=observation,
        history={},
        step_index=0,
    )
    assert proposal.action.kind == "skill"
    assert proposal.action.skill_name == "ABSTAIN"
    assert planner.provider_version is None


def test_holm_bonferroni_and_mcnemar_are_deterministic() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(6, 0) < 0.05
    rows = []
    for index, hypothesis in enumerate(HYPOTHESES):
        rows.append(
            PairedTestResult(
                hypothesis=hypothesis,
                n_pairs=10,
                n_treatment_success=5,
                n_control_success=4,
                effect=0.1,
                statistic=1.0,
                p_value_raw=0.01 * (index + 1),
            )
        )
    table = holm_bonferroni(rows)
    assert len(table.rows) == 8
    assert table.rejected >= 0
    assert all(row.p_value_holm >= row.p_value_raw for row in table.rows)
