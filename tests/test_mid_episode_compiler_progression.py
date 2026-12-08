"""v1.3.2: atomic compiler must be ledger-aware mid-episode."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from bigsmall_harness.runtime.generalized_planner import (
    _ROUTE_PLANS,
    MethodScenePlanner,
    _RawPlan,
)

SCENE_ROUTES = {
    "S-D1": [tuple(item["skill"] for item in _ROUTE_PLANS["S-D1"])],
    "S-D2": [tuple(item["skill"] for item in _ROUTE_PLANS["S-D2"])],
    "S-D3": [tuple(item["skill"] for item in _ROUTE_PLANS["S-D3"])],
}


class FakeVision:
    def __init__(self, scene_id: str) -> None:
        self.scene_id = scene_id
        self.calls = 0

    def request(self, **kwargs: Any) -> _RawPlan:
        self.calls += 1
        history = kwargs.get("history") or {}
        completed = [
            str(item.get("skill", "")).upper()
            for item in history.get("completed_steps", [])
            if isinstance(item, dict)
        ]
        route = list(SCENE_ROUTES[self.scene_id][0])
        if kwargs.get("next_only"):
            remaining = route[len(completed) :]
            steps = remaining[:1]
        else:
            steps = route[len(completed) :]
        text = json.dumps(
            {
                "steps": [{"skill": skill, "params": {}} for skill in steps],
                "rationale": "fake next remaining",
            }
        )
        return _RawPlan(
            text=text,
            prompt_tokens=1,
            completion_tokens=1,
            wall_s=0.0,
            provider="fake",
            images_sent=0,
            overlay_applied=False,
            camera_ids=(),
            calls=1,
        )


def _obs(scene_id: str, sim_s: float = 10.0) -> Any:
    return SimpleNamespace(
        metadata={"scene_id": scene_id, "scene_variant": ""},
        active_effects={},
        sim_time_s=sim_s,
        observation_id="obs",
        context_hash="hash",
        cameras=[],
        tcp_pose=[0.0, 0.0, 0.0],
    )


@pytest.mark.parametrize("scene_id", ["S-D1", "S-D2", "S-D3"])
@pytest.mark.parametrize("cloud_policy", ["every_turn", "periodic"])
def test_compiler_progresses_by_ledger_not_step_zero(scene_id: str, cloud_policy: str) -> None:
    planner = MethodScenePlanner(
        method="test",
        use_cloud=True,
        cloud_policy=cloud_policy,
        cloud_period_s=0.1,
    )
    planner._cloud = FakeVision(scene_id)  # noqa: SLF001
    completed: list[dict[str, Any]] = []
    actions: list[str] = []
    parse_errors = 0
    for step_index in range(10):
        output = planner.propose(
            instruction="test",
            observation=_obs(scene_id),
            history={"completed_steps": completed, "active_effects": {}},
            step_index=step_index,
        )
        if output.action.kind == "stop":
            break
        if output.metadata.get("parse_error"):
            parse_errors += 1
        actions.append(str(output.action.skill_name).upper())
        completed.append(
            {
                "skill": str(output.action.skill_name).upper(),
                "params": dict(output.action.params),
            }
        )
        assert planner._last_failure is None  # noqa: SLF001
    assert parse_errors <= 1
    assert actions == list(SCENE_ROUTES[scene_id][0])
    assert len(actions) == len(SCENE_ROUTES[scene_id][0])
    assert actions[0] != actions[1]


@pytest.mark.parametrize(
    ("scene_id", "completed"),
    [
        ("S-D1", ("BIMANUAL_PICK",)),
        ("S-D2", ("HOLD_SUPPORT",)),
        ("S-D3", ("LEFT_PICK_ROD",)),
    ],
)
def test_mid_episode_full_plan_must_use_remaining_route(
    scene_id: str, completed: tuple[str, ...]
) -> None:
    planner = MethodScenePlanner(method="test", use_cloud=True)
    remaining = planner._remaining_route(scene_id, "", completed)  # noqa: SLF001
    assert remaining
    actions, error = planner._valid_actions(  # noqa: SLF001
        scene_id,
        [{"skill": remaining[0]["skill"], "params": remaining[0].get("params", {})}],
        next_only=True,
        completed_skills=completed,
    )
    assert error is None
    assert actions[0]["skill"] == remaining[0]["skill"]
    wrong, error = planner._valid_actions(  # noqa: SLF001
        scene_id,
        [{"skill": completed[-1], "params": {}}],
        next_only=True,
        completed_skills=completed,
    )
    assert error is not None
    assert wrong == ()


def test_compiler_completion_uses_remaining_route_after_failed_model_plan() -> None:
    planner = MethodScenePlanner(method="test", use_cloud=True)
    planner._cloud = FakeVision("S-D1")  # noqa: SLF001
    # A model that insists on replaying Step 0 must be handled as remaining Step 1.
    broken = MethodScenePlanner(method="test", use_cloud=True)
    broken._cloud = FakeVision("S-D1")  # noqa: SLF001
    broken._valid_actions = lambda *args, **kwargs: (  # type: ignore[assignment]
        (),
        "D1 requires two pick/place pairs",
    )
    plan = broken._request(  # noqa: SLF001
        observation=_obs("S-D1"),
        instruction="test",
        history={"completed_steps": [{"skill": "BIMANUAL_PICK", "params": {}}]},
        next_only=True,
        failure=None,
    )
    assert plan.actions[0]["skill"] == "BIMANUAL_PLACE"
