from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from bigsmall_harness.app import AppSpec
from bigsmall_harness.core.safety import SafetyLimits, WorkspaceBounds
from bigsmall_harness.devtools.leak_audit import audit_python_file
from bigsmall_harness.drivers import DriverRegistry
from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.middleware.base import ActionContext
from bigsmall_harness.middleware.consistency_gate import ConsistencyGateMiddleware
from bigsmall_harness.models.gateway import ModelProfile
from bigsmall_harness.perception import WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.skills import SkillContext, SkillDAGExecutor, SkillRegistry, SkillStep, skill


@pytest.mark.parametrize("stage", ["shadow", "dry_run"])
def test_simulator_control_queries_check_driver_stage(stage: Any) -> None:
    driver = DriverRegistry().create("fake_arm", stage=stage)
    driver.connect()
    try:
        for operation in ("inject_fault", "reset_scene"):
            with pytest.raises(PermissionError, match="仿真"):
                driver.query(operation, {})
    finally:
        driver.disconnect()


def test_mujoco_profile_can_declare_planning_and_explicit_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_EXAMPLE_MODEL", "local-example")
    monkeypatch.setenv("APP_EXAMPLE_ENDPOINT", "http://127.0.0.1:11435")
    model = ModelProfile.model_validate(
        {
            "tier": "edge",
            "provider": "ollama",
            "model": "default",
            "model_env": "APP_EXAMPLE_MODEL",
            "base_url": "http://127.0.0.1:11434",
            "base_url_env": "APP_EXAMPLE_ENDPOINT",
        }
    )
    assert (model.model, model.base_url) == ("local-example", "http://127.0.0.1:11435")
    spec = AppSpec.model_validate({"planning_mode": "llm_first", "attach_camera_frame": True})
    assert spec.planning_mode == "llm_first" and spec.attach_camera_frame is True
    assert AppSpec().planning_mode == "routes_first"


def test_mujoco_registry_transmits_the_authoritative_shield_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, Any] = {}

    def adapter(name: str, **kwargs: Any) -> FakeManipulationAdapter:
        assert name == "bigsmall_franka"
        received.update(kwargs)
        return FakeManipulationAdapter()

    monkeypatch.setattr("bigsmall_harness.drivers.registry.create_adapter", adapter)
    limits = SafetyLimits(workspace=WorkspaceBounds(z_max=0.1))
    DriverRegistry().create(
        "mujoco_franka",
        transport="inprocess",
        safety_limits=limits,
        adapter_kwargs={"safety_limits": {"workspace": {"z_max": 0.9}}},
    )
    assert received["safety_limits"] == limits.model_dump(mode="json")


@pytest.mark.parametrize(("enabled", "observed_drop"), [(True, True), (False, True), (True, False)])
def test_grasp_slip_recovers_only_with_online_drop_and_never_redispatches_original(
    enabled: bool,
    observed_drop: bool,
) -> None:
    predicates = {"target_dropped": False, "holding_object": False, "estop_clear": True}
    commands: list[tuple[str, bool]] = []

    def context() -> SkillContext:
        index = len(commands)
        obs = ObservationPayload(
            observation_id=f"observation-{index}",
            episode_id="episode",
            step_index=index,
            sim_time_s=float(index),
            wall_time_s=0,
            context_hash="context",
            active_effects=dict(predicates),
        )
        return SkillContext(
            WorldState(
                state_id=obs.observation_id,
                clock_domain=obs.clock_domain,
                timestamp_s=obs.sim_time_s,
                predicates=dict(predicates),
                observation_id=obs.observation_id,
            ),
            obs,
        )

    @skill(
        name="grasp",
        postconditions=("holding_object",),
        fallback_skill="recover",
        requires_hitl=True,
    )
    def grasp(_: SkillContext, __: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="original", kind="skill", skill_name="GRASP"),)

    @skill(name="recover", preconditions=("target_dropped",), postconditions=("holding_object",))
    def recover(_: SkillContext, __: dict[str, Any]) -> Iterable[ActionPayload]:
        return (ActionPayload(action_id="reacquire", kind="skill", skill_name="GRASP"),)

    def dispatch(action: ActionPayload, _: ObservationPayload, approval: bool) -> StepFeedback:
        commands.append((action.step_id, approval))
        if action.action_id == "original":
            predicates["target_dropped"] = observed_drop
            obs = context().observation
            return StepFeedback(
                accepted=False,
                error_code="GRASP_SLIP",
                physics_steps=30,
                sim_time_s=obs.sim_time_s,
                observation=obs,
            )
        predicates.update(target_dropped=False, holding_object=True)
        obs = context().observation
        return StepFeedback(
            accepted=True, physics_steps=30, sim_time_s=obs.sim_time_s, observation=obs
        )

    registry = SkillRegistry()
    registry.register(grasp)
    registry.register(recover)
    executor = SkillDAGExecutor(
        registry,
        context,
        dispatch,
        allow_simulated_grasp_recovery=enabled,
        autonomous_skills=("grasp", "recover"),
    )
    (result,) = executor.execute((SkillStep("pick", "grasp"),))
    if enabled and observed_drop:
        assert result.status == "SUCCEEDED"
        assert commands == [("pick:0", False), ("pick:fallback:0", False)]
        assert executor.local_recoveries == 1
        assert executor.ledger.completed_resubmissions == 0
        assert "pick" in executor.ledger.summary()["committed_steps"]
        predicates["holding_object"] = False
        (repeated,) = executor.execute((SkillStep("pick", "grasp"),))
        assert repeated.metadata["reason"] == "IRREVERSIBLE_STEP_PROTECTED"
        assert commands == [("pick:0", False), ("pick:fallback:0", False)]
    else:
        assert result.status == "NEEDS_RECOVERY"
        assert commands == [("pick:0", False)]


def test_mujoco_ast_audits_online_pose_reads_and_skips_only_evaluator(tmp_path: Path) -> None:
    adapter = tmp_path / "bigsmall_franka.py"
    adapter.write_text(
        "class BigSmallFrankaAdapter:\n"
        "    def observe(self):\n"
        "        return self._scene.scene_parameters, self._capture._backend._data.xpos\n"
        "    def evaluate_offline(self):\n"
        "        return self._capture._backend._data.qpos\n",
        encoding="utf-8",
    )
    findings = audit_python_file(adapter)
    assert {finding.symbol for finding in findings} >= {"_scene", "scene_parameters", "xpos"}
    assert {finding.line for finding in findings} == {3}


def test_g3_rejects_a_displaced_rgbd_target_even_after_motion_settles() -> None:
    original = ObservationPayload(
        observation_id="original",
        episode_id="episode",
        sim_time_s=0,
        wall_time_s=0,
        step_index=0,
        context_hash="calibrated-scene",
        metadata={"online_target_center_m": [0.30, 0.0, 0.07]},
    )
    settled = original.model_copy(
        update={
            "observation_id": "settled",
            "sim_time_s": 0.25,
            "metadata": {"online_target_center_m": [0.30, 0.05, 0.07]},
        }
    )
    action = ActionPayload(
        action_id="approach",
        kind="eef_pose",
        target_object="target",
        target_pose=(0.30, 0.0, 0.07),
    )
    gate = ConsistencyGateMiddleware()
    old = gate.before_action(
        ActionContext(
            "episode",
            "move",
            settled,
            action,
            source_observation=original,
            geometric_error_bound_m=0.0025,
            motion_bound_m_s=0.0,
        )
    )
    assert old.outcome == "REJECT" and old.metadata["bound_at_completion_m"] == pytest.approx(
        0.0525
    )
    fresh = gate.before_action(
        ActionContext(
            "episode",
            "move",
            settled,
            action.model_copy(update={"target_pose": (0.30, 0.05, 0.07)}),
            source_observation=settled,
            geometric_error_bound_m=0.0025,
            motion_bound_m_s=0.0,
        )
    )
    assert fresh.outcome == "ALLOW"


@pytest.mark.parametrize(
    ("sensor_status", "metadata"),
    [("UNKNOWN", {}), ("VALID", {"online_target_center_m": [1 << 1025, 0.0, 0.07]})],
)
def test_g3_does_not_send_an_action_when_current_rgbd_frame_is_unusable(
    sensor_status: str, metadata: dict[str, Any]
) -> None:
    source = ObservationPayload(
        observation_id="visible",
        episode_id="episode",
        sim_time_s=0,
        wall_time_s=0,
        step_index=0,
        context_hash="calibrated-scene",
        metadata={"online_target_center_m": [0.30, 0.0, 0.07]},
    )
    missing = source.model_copy(
        update={
            "observation_id": "depth-unavailable",
            "sim_time_s": 0.25,
            "sensor_status": sensor_status,
            "metadata": metadata,
        }
    )
    action = ActionPayload(
        action_id="approach",
        kind="eef_pose",
        target_object="target",
        target_pose=(0.30, 0.0, 0.07),
    )
    decision = ConsistencyGateMiddleware().before_action(
        ActionContext(
            "episode",
            "move",
            missing,
            action,
            source_observation=source,
            geometric_error_bound_m=0.0025,
            motion_bound_m_s=0.0,
        )
    )
    assert decision.outcome == "REJECT"
    assert "identity_or_sensor_unknown" in decision.reasons
