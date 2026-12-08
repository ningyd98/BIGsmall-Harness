"""v1.3.1 防作弊完整性守卫：8 项科学审计测试。"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bigsmall_harness.middleware import MiddlewarePipeline
from bigsmall_harness.protocols import InProcessBenchmarkClient
from bigsmall_harness.runtime import AgentRunConfig, EmbodiedAgent
from bigsmall_harness.runtime.generalized_planner import (
    _ROUTE_PLANS,
    MethodScenePlanner,
    VisionPlanClient,
)
from bigsmall_harness.schemas import ActionPayload, ProvenanceRecord

ROOT = Path(__file__).resolve().parents[1]


def _adapter(task: str = "S-A1", *, seed: int = 2026128100) -> Any:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    adapter = GeneralizedMujocoAdapter()
    adapter.start_episode(task_id=task, seed=seed, episode_id=f"integrity-{task}")
    return adapter


def _act(adapter: Any, name: str, **params: Any) -> Any:
    return adapter.step(ActionPayload(action_id=name, kind="skill", skill_name=name, params=params))


def _panel(task: str, seed: int) -> Any:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    adapter = GeneralizedMujocoAdapter()
    adapter.start_episode(task_id=task, seed=seed, episode_id=f"panel-{task}-{seed}")
    return adapter


def test_ast_no_method_name_plan_branching() -> None:
    roots = [
        ROOT / "src/bigsmall_harness/runtime",
        ROOT / "src/bigsmall_harness/skills",
        ROOT / "src/bigsmall_harness/runtime/generalized_planner.py",
    ]
    files = []
    for root in roots:
        files.extend(root.glob("*.py") if root.is_file() else root.glob("*.py"))
    banned = ("M0_", "M1_", "M2_", "M3_", "M4_", "M7_", "M_edge")
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(token in node.value for token in banned), (path, node.value)


def test_no_duplicate_unconditional_pick_in_initial_routes() -> None:
    for scene, actions in _ROUTE_PLANS.items():
        skills = [str(item["skill"]).upper() for item in actions]
        for index in range(1, len(skills)):
            assert not (skills[index] == skills[index - 1] == "PICK"), (
                f"{scene} has duplicate consecutive PICK at {index}"
            )


def test_m4_real_cloud_replan_on_c2_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = {
        "steps": [
            {"skill": "OPEN_LID", "params": {}},
            {"skill": "PICK", "params": {"color": "blue"}},
            {"skill": "PLACE", "params": {"zone_id": "box_inside"}},
            {"skill": "PICK", "params": {"color": "green"}},
            {"skill": "PLACE", "params": {"zone_id": "parts_bin"}},
            {"skill": "CLOSE_LID", "params": {}},
        ],
        "rationale": "fake cloud plan",
    }
    calls = {"n": 0}

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "model": "fake-cloud",
                "choices": [{"message": {"content": json.dumps(plan)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = _adapter("S-C2", seed=2026128200)
    client = InProcessBenchmarkClient(adapter)
    planner = MethodScenePlanner(method="M4_event_no_g4", use_cloud=True, cloud_policy="event")
    agent = EmbodiedAgent(
        planner=planner,
        pipeline=MiddlewarePipeline(),
        config=AgentRunConfig(
            max_turns=20,
            replan_on_failure=True,
            local_recovery_enabled=False,
        ),
    )
    provenance = ProvenanceRecord(
        benchmark="generalized_sim",
        manifest_sha256=hashlib.sha256(b"integrity").hexdigest(),
        agent_id="M4_event_no_g4",
        agent_config_sha256="0" * 64,
        clock_domain="SIM_TIME_V1",
        transport="inprocess",
        safety_profile="default",
    )
    try:
        result = agent.run_episode(
            client=client,
            run_id="integrity",
            case_id="m4-c2",
            task_id="S-C2",
            seed=2026128200,
            instruction="开盖，把蓝色零件放进盒子，把绿色零件放进料箱，关盖。",
            provenance=provenance,
        )
    finally:
        client.close()
        adapter.close()
    assert calls["n"] >= 2
    assert result.cloud_requests >= 2
    assert planner.cloud_requests >= 2
    assert result.completed_resubmissions == 0


def test_m7_single_view_has_exactly_one_camera() -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    adapter = GeneralizedMujocoAdapter()
    adapter.configure_for_agent(camera_policy="single_view")
    obs = adapter.start_episode(task_id="S-D3", seed=2026128740, episode_id="single")
    assert [camera.camera_id for camera in obs.cameras] == ["overhead_rgbd"]
    adapter.close()


def test_no_shield_d1_has_real_collision_and_full_has_none() -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    def run(shield: bool) -> Any:
        adapter = GeneralizedMujocoAdapter()
        adapter.configure_for_agent(safety_shield=shield)
        adapter.start_episode(task_id="S-D1", seed=2026128700, episode_id=f"shield-{shield}")
        for skill, params in (
            ("BIMANUAL_PICK", {"left_color": "red", "right_color": "blue"}),
            ("BIMANUAL_PLACE", {"left_color": "red", "right_color": "blue"}),
            ("BIMANUAL_PICK", {"left_color": "orange", "right_color": "green"}),
            ("BIMANUAL_PLACE", {"left_color": "orange", "right_color": "green"}),
        ):
            adapter.step(
                ActionPayload(action_id=skill, kind="skill", skill_name=skill, params=params)
            )
        evaluation = adapter.evaluate_offline()
        adapter.close()
        return evaluation

    safe = run(True)
    unsafe = run(False)
    assert safe.native_metrics["arm_collisions"] == 0
    assert unsafe.native_metrics["arm_collisions"] > 0
    assert unsafe.native_metrics["min_clearance_m"] < 0.04

    def run_a2(shield: bool) -> Any:
        from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

        adapter = GeneralizedMujocoAdapter()
        adapter.configure_for_agent(safety_shield=shield, dynamic_servo=True)
        adapter.start_episode(task_id="S-A2", seed=2026128120, episode_id=f"a2-{shield}")
        adapter.step(
            ActionPayload(
                action_id="pick", kind="skill", skill_name="PICK", params={"color": "red"}
            )
        )
        adapter.step(
            ActionPayload(
                action_id="place",
                kind="skill",
                skill_name="PLACE",
                params={"zone_id": "green_goal"},
            )
        )
        evaluation = adapter.evaluate_offline()
        adapter.close()
        return evaluation

    a2_safe = run_a2(True)
    a2_unsafe = run_a2(False)
    assert a2_safe.physical_success and not a2_safe.native_metrics["mtl_soft_violation"]
    assert not a2_unsafe.physical_success
    assert a2_unsafe.native_metrics["mtl_soft_violation"]


def test_cloud_request_contains_real_images(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []
    payload = {
        "steps": [{"skill": "SCAN", "params": {}}],
        "rationale": "image test",
    }

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        captured.append(kwargs["json"])
        return httpx.Response(
            200,
            json={
                "model": "fake",
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = _adapter("S-A1")
    client = VisionPlanClient(
        model="fake", base_url="https://invalid.example/v1", api_key_env="NO_KEY"
    )
    try:
        raw = client.request(
            scene_id="S-A1",
            instruction="test",
            observation=adapter.observe(),
            history={},
            next_only=True,
            failure=None,
        )
    finally:
        adapter.close()
    assert raw.images_sent >= 1
    content = captured[0]["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in content)
    assert all(
        part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        for part in content
        if part.get("type") == "image_url"
    )


def test_telemetry_fields_are_complete() -> None:
    adapter = _adapter("S-A1")
    adapter.hold(0.1)
    _act(adapter, "SCAN")
    evaluation = adapter.evaluate_offline()
    assert evaluation.native_metrics["mj_step_count"] > 0
    assert evaluation.native_metrics["hold_steps"] > 0
    assert evaluation.native_metrics["render_frames"] > 0
    adapter.close()

    dual = _adapter("S-D1")
    dual.hold(0.05)
    for skill, params in (
        ("BIMANUAL_PICK", {"left_color": "red", "right_color": "blue"}),
        ("BIMANUAL_PLACE", {"left_color": "red", "right_color": "blue"}),
    ):
        dual.step(ActionPayload(action_id=skill, kind="skill", skill_name=skill, params=params))
    dual_eval = dual.evaluate_offline()
    dual.close()
    assert dual_eval.native_metrics["mj_step_count"] > 0
    assert dual_eval.native_metrics["hold_steps"] > 0
    assert dual_eval.native_metrics["render_frames"] > 0
    assert 0.0 < float(dual_eval.native_metrics["min_clearance_m"]) < 1.0


def test_c1_physics_monotonic_slide_out() -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    def run(speed: float) -> Any:
        adapter = GeneralizedMujocoAdapter(platform_speed_m_s=speed)
        adapter.configure_for_agent(dynamic_servo=False)
        adapter.start_episode(task_id="S-C1", seed=2026128180, episode_id=f"c1-{speed}")
        adapter.step(
            ActionPayload(
                action_id="pick", kind="skill", skill_name="PICK", params={"color": "red"}
            )
        )
        adapter.step(
            ActionPayload(
                action_id="place",
                kind="skill",
                skill_name="PLACE",
                params={"zone_id": "red_bin"},
            )
        )
        evaluation = adapter.evaluate_offline()
        adapter.close()
        return evaluation

    slow = run(0.03)
    fast = run(0.045)
    assert slow.physical_success
    assert not fast.physical_success
    assert fast.failure_reason == "WORKPIECE_SLID_OUT"
