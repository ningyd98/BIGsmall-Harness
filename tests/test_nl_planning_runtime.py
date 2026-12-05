from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.drivers import EnvAdapterDriver
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.models import ModelGateway
from bigsmall_harness.replay.session_replay import reproduce_session

_ROUTE = "预设任务"
_FREE_TEXT = "请看看架子边桌面上的情况"


def _app(
    root: Path,
    transport: Callable[[httpx.Request], httpx.Response],
    **options: Any,
) -> EmbodiedApp:
    spec = AppSpec.model_validate(
        {
            "session_root": root,
            "middleware": {"pause_world_during_thinking": True},
            "models": [
                {
                    "tier": "cloud",
                    "provider": "openai_compatible",
                    "base_url": "https://cloud.test/v1",
                    "model": "云模型",
                },
                {
                    "tier": "edge",
                    "provider": "ollama",
                    "base_url": "http://edge.test",
                    "model": "本地模型",
                },
            ],
            "mission_routes": [
                {
                    "keywords": [_ROUTE],
                    "steps": [{"step_id": "preset", "skill_name": "hold_position"}],
                }
            ],
            **options,
        }
    )
    app = EmbodiedApp(spec)
    app.models = ModelGateway(spec.models, transport=httpx.MockTransport(transport))
    return app


def _completion(host: str, *, skill: str = "observe_workspace") -> httpx.Response:
    answer = json.dumps(
        {
            "reasoning_summary": "先采集最新画面，确认当前工作台状态。",
            "steps": [{"step_id": "scan", "skill_name": skill, "inputs": {}, "depends_on": []}],
        },
        ensure_ascii=False,
    )
    if host == "edge.test":
        return httpx.Response(200, json={"message": {"content": answer}, "eval_count": 18})
    return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})


def test_llm_first_cloud_timeout_plans_at_edge_and_emits_public_summary(tmp_path: Path) -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "cloud.test":
            raise httpx.ReadTimeout("验收模拟超时", request=request)
        return _completion(request.url.host)

    app = _app(tmp_path, respond, planning_mode="llm_first")
    try:
        mission = app.run_once(_FREE_TEXT, timeout_s=5)
        assert mission.status == "SUCCEEDED", mission.detail
        assert calls == ["cloud.test", "edge.test"]
        (plan,) = [event for event in app.events.since(0) if event.type == "mission_plan"]
        assert plan.payload["planner_source"] == "edge_llm"
        assert plan.payload["model_name"] == "本地模型"
        assert plan.payload["tokens"] == 18
        assert plan.payload["repair_attempts"] == 0
        assert "工作台" in plan.payload["reasoning_summary"]
    finally:
        app.stop()


@pytest.mark.parametrize("allow", [False, True])
def test_model_unavailable_has_explicit_route_fallback_policy(tmp_path: Path, allow: bool) -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("验收模拟离线", request=request)

    app = _app(tmp_path, offline, planning_mode="llm_first", allow_route_fallback=allow)
    try:
        mission = app.run_once(_ROUTE, timeout_s=5)
        events = app.events.since(0)
        records = [event for event in events if event.type == "planner_fallback"]
        plans = [event for event in events if event.type == "mission_plan"]
        if allow:
            assert mission.status == "SUCCEEDED"
            assert [event.mission_id for event in records] == [mission.mission_id]
            assert plans[0].payload["planner_source"] == "route_fallback"
            assert plans[0].payload["steps"][0]["step_id"] == "preset"
        else:
            assert mission.status == "FAILED" and "模型" in mission.detail
            assert not plans and not records
    finally:
        app.stop()


def test_replay_does_not_create_new_actions_for_unplanned_failed_mission(tmp_path: Path) -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("验收模拟离线", request=request)

    app = _app(tmp_path / "source", offline, planning_mode="llm_first", allow_route_fallback=False)
    try:
        original = app.run_once(_ROUTE, timeout_s=5)
        assert original.status == "FAILED"
        assert all(event.type != "mission_plan" for event in app.events.since(0))
    finally:
        app.stop()
    result = reproduce_session(app.events.session_dir, tmp_path / "replay")
    assert result["missions"][0]["status"] == "FAILED"
    events = (Path(result["session_dir"]) / "events.jsonl").read_text(encoding="utf-8")
    assert all(json.loads(line)["type"] != "action_dispatch" for line in events.splitlines())


def test_invalid_cloud_plan_retries_at_edge_without_rule_fallback(tmp_path: Path) -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "cloud.test":
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        return _completion(request.url.host)

    app = _app(tmp_path, respond, planning_mode="llm_first")
    try:
        mission = app.run_once(_FREE_TEXT, timeout_s=4)
        assert mission.status == "SUCCEEDED", mission.detail
        assert calls == ["cloud.test", "edge.test"]
        (plan,) = [event for event in app.events.since(0) if event.type == "mission_plan"]
        assert plan.payload["planner_source"] == "edge_llm"
        assert plan.payload["repair_attempts"] == 1
        assert app.models.status()["current_tier"] == "edge"
    finally:
        app.stop()


def test_default_routes_first_accepts_previous_model_plan_arrays(tmp_path: Path) -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        plan = json.dumps([{"step_id": "scan", "skill_name": "observe_workspace"}])
        return httpx.Response(200, json={"choices": [{"message": {"content": plan}}]})

    app = _app(tmp_path, respond)
    try:
        mission = app.run_once(_FREE_TEXT, timeout_s=4)
        assert mission.status == "SUCCEEDED", mission.detail
        (plan,) = [event for event in app.events.since(0) if event.type == "mission_plan"]
        assert plan.payload["planner_source"] == "cloud_llm"
        assert plan.payload["steps"][0]["inputs"] == {}
    finally:
        app.stop()


def test_rule_fallback_plan_reports_consumed_tokens_and_repairs(tmp_path: Path) -> None:
    def invalid(request: httpx.Request) -> httpx.Response:
        if request.url.host == "edge.test":
            return httpx.Response(200, json={"message": {"content": "{}"}, "eval_count": 17})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"total_tokens": 17},
            },
        )

    app = _app(tmp_path, invalid, planning_mode="llm_first")
    try:
        assert app.run_once(_ROUTE, timeout_s=5).status == "SUCCEEDED"
        (plan,) = [event for event in app.events.since(0) if event.type == "mission_plan"]
        assert plan.payload["planner_source"] == "route_fallback"
        assert plan.payload["tokens"] == 51
        assert plan.payload["repair_attempts"] == 2
        assert plan.payload["latency_ms"] > 0
    finally:
        app.stop()


def test_mujoco_invalid_coordinate_input_is_repaired_before_skill_execution(tmp_path: Path) -> None:
    sample = Path(__file__).parents[1] / "apps/tabletop_arm_workstation"
    spec = AppSpec.from_yaml(sample / "app.yaml", profile=sample / "profiles/mujoco_franka.yaml")
    spec = spec.model_copy(update={"session_root": tmp_path})
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        answer = {
            "reasoning_summary": "刷新工作台观测。",
            "steps": [
                {
                    "step_id": "scan",
                    "skill_name": "scan_workspace",
                    "inputs": {"planning_target_m": [0.4, 0.1, 0.2]} if calls == 1 else {},
                    "depends_on": [],
                }
            ],
        }
        return httpx.Response(200, json={"message": {"content": json.dumps(answer)}})

    sim = EnvAdapterDriver(FakeManipulationAdapter(render_camera=True), driver_id="bigsmall_franka")
    app = EmbodiedApp(spec, driver=sim)
    app.models = ModelGateway(spec.models, transport=httpx.MockTransport(respond))
    try:
        mission = app.run_once("请看一眼桌面", timeout_s=5)
        assert mission.status == "SUCCEEDED", mission.detail
        assert calls == 2
        (plan,) = [event for event in app.events.since(0) if event.type == "mission_plan"]
        assert plan.payload["repair_attempts"] == 1
        assert plan.payload["steps"][0]["inputs"] == {}
    finally:
        app.stop()


def test_runtime_planning_mode_switch_respects_route_and_edge_controls(tmp_path: Path) -> None:
    models: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        models.append(request.url.host)
        return _completion(request.url.host)

    app = _app(tmp_path, respond)
    try:
        assert app.run_once(_ROUTE, timeout_s=4).status == "SUCCEEDED"
        assert models == []
        app.set_planning_mode("edge_only")
        assert app.state()["planning_mode"] == "edge_only"
        assert app.run_once(_ROUTE, timeout_s=4).status == "SUCCEEDED"
        assert models == ["edge.test"]
        assert app.models.status()["current_tier"] == "edge"
        app.set_planning_mode("routes_only")
        assert app.run_once(_FREE_TEXT, timeout_s=4).status == "FAILED"
        assert models == ["edge.test"]
        mode_events = [
            e.payload["planning_mode"]
            for e in app.events.since(0)
            if e.type == "planner_mode_changed"
        ]
        assert mode_events == ["edge_only", "routes_only"]
    finally:
        app.stop()
