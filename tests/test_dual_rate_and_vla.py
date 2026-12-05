from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import pytest

from bigsmall_harness.perception import WorldState
from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback


@dataclass
class Loop:
    observations: int = 0
    dispatched: list[tuple[float, ActionPayload]] = field(default_factory=list)
    planning: list[tuple[float, str]] = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)
    reject_first: bool = False

    def observe(self) -> tuple[ObservationPayload, WorldState]:
        self.observations += 1
        obs = ObservationPayload(
            episode_id="loopback",
            step_index=self.observations,
            observation_id=f"obs-{self.observations}",
            context_hash=f"ctx-{self.observations}",
            sim_time_s=float(self.observations),
            wall_time_s=time.time(),
            metadata={"truth_pose": [8, 7, 6]},
        )
        return obs, WorldState(
            state_id=obs.observation_id,
            observation_id=obs.observation_id,
            timestamp_s=obs.sim_time_s,
            clock_domain=obs.clock_domain,
            proprio={"truth_pose": [8, 7, 6]},
        )

    def dispatch(self, action: ActionPayload, source: ObservationPayload) -> StepFeedback:
        assert action.kind != "action_chunk"
        assert action.source_observation_id == source.observation_id
        assert action.source_context_hash == source.context_hash
        self.dispatched.append((time.monotonic(), action))
        rejected = self.reject_first and len(self.dispatched) == 1
        return StepFeedback(
            accepted=not rejected,
            error_code="EVIDENCE_STALE" if rejected else None,
            details={"recovery_allowed": rejected},
            sim_time_s=source.sim_time_s,
        )

    def plan(self, request, reason):
        from bigsmall_harness.policies import PolicyGoal

        assert request.observation.metadata == {}
        assert "truth_pose" not in request.world_state.proprio
        self.planning.append((time.monotonic(), reason))
        time.sleep(0.08)
        return PolicyGoal(subgoal="advance gently")


def test_loopback_vla_consumes_chunks_at_20_hz_while_slow_planner_runs():
    from bigsmall_harness.policies import (
        DualRateController,
        MockVLAPolicyServer,
        VLAHttpPolicyClient,
    )

    loop = Loop()
    with MockVLAPolicyServer(chunk_size=4) as server, VLAHttpPolicyClient(server.url) as policy:
        assert policy.health()
        result = DualRateController(policy, fast_hz=20, slow_hz=2).run(
            "move the arm",
            observe=loop.observe,
            dispatch=loop.dispatch,
            should_stop=loop.stop.is_set,
            slow_plan=loop.plan,
            max_steps=24,
        )
        assert server.predict_requests == 6
    assert result.reason == "max_steps"
    assert result.metrics.accepted_steps == 24
    assert result.metrics.slow_plans >= 3
    assert 18 <= result.metrics.fast_hz <= 22
    assert 1.6 <= result.metrics.slow_hz <= 2.4
    times, actions = zip(*loop.dispatched, strict=True)
    measured = (len(times) - 1) / (times[-1] - times[0])
    assert 18 <= measured <= 22
    assert [a.delta_pose for a in actions[:4]] == [
        (0.001, 0, 0),
        (0.002, 0, 0),
        (0.003, 0, 0),
        (0.004, 0, 0),
    ]
    assert len({a.source_observation_id for a in actions[:4]}) == 1
    assert actions[4].source_observation_id != actions[0].source_observation_id
    assert any(loop.planning[1][0] < sent < loop.planning[1][0] + 0.08 for sent in times)
    print(f"dispatch_hz={measured:.3f} {result.metrics.model_dump_json()} requests=6")


@pytest.mark.parametrize("adapter", ["bigsmall_v1", "lerobot_http", "openvla_http"])
def test_http_adapters_return_one_action_per_predict(adapter):
    from bigsmall_harness.policies import MockVLAPolicyServer, PolicyRequest, VLAHttpPolicyClient

    observation, world_state = Loop().observe()
    request = PolicyRequest(observation=observation, world_state=world_state, task_text="advance")
    with MockVLAPolicyServer(protocol_adapter=adapter) as server:
        with VLAHttpPolicyClient(server.url, protocol_adapter=adapter) as policy:
            first, second = policy.predict(request), policy.predict(request)
            assert first.action.delta_pose == (0.001, 0, 0)
            assert second.action.delta_pose == (0.002, 0, 0)
            assert server.predict_requests == 1
            assert "truth_pose" not in str(server.last_request)


def test_g3_rejection_discards_remaining_chunk_before_replanning():
    from bigsmall_harness.policies import (
        DualRateController,
        MockVLAPolicyServer,
        VLAHttpPolicyClient,
    )

    loop = Loop(reject_first=True)
    with MockVLAPolicyServer(chunk_size=4) as server, VLAHttpPolicyClient(server.url) as policy:
        result = DualRateController(policy).run(
            "move the arm",
            observe=loop.observe,
            dispatch=loop.dispatch,
            should_stop=loop.stop.is_set,
            slow_plan=loop.plan,
            max_steps=3,
        )
        assert server.predict_requests == 2
    assert [reason for _, reason in loop.planning] == ["initial", "g3_rejected"]
    assert [a.delta_pose for _, a in loop.dispatched] == [
        (0.001, 0, 0),
        (0.001, 0, 0),
        (0.002, 0, 0),
    ]
    assert result.metrics.replans == 1


def test_http_timeout_replans_without_dispatching_unavailable_policy_motion():
    from bigsmall_harness.policies import (
        DualRateController,
        MockVLAPolicyServer,
        VLAHttpPolicyClient,
    )

    loop = Loop()
    with MockVLAPolicyServer(delay_s=0.1) as server:
        with VLAHttpPolicyClient(server.url, timeout_s=0.02) as policy:
            result = DualRateController(policy).run(
                "move the arm",
                observe=loop.observe,
                dispatch=loop.dispatch,
                should_stop=loop.stop.is_set,
                slow_plan=loop.plan,
                max_steps=2,
            )
    assert result.reason == "max_steps"
    assert result.metrics.timeouts == 2
    assert [reason for _, reason in loop.planning] == ["initial", "timeout"]
    assert not loop.dispatched


def test_estop_interrupts_pending_http_without_dispatch():
    from bigsmall_harness.policies import (
        DualRateController,
        MockVLAPolicyServer,
        PolicyGoal,
        VLAHttpPolicyClient,
    )

    loop = Loop()
    with MockVLAPolicyServer(delay_s=0.2) as server:
        with VLAHttpPolicyClient(server.url, timeout_s=0.25) as policy:
            stop_time: list[float] = []

            def estop_during_inference() -> None:
                assert server.request_received.wait(1)
                stop_time.append(time.monotonic())
                loop.stop.set()

            stopper = threading.Thread(target=estop_during_inference, daemon=True)
            stopper.start()
            result = DualRateController(policy).run(
                "move the arm",
                initial_goal=PolicyGoal(subgoal="advance"),
                observe=loop.observe,
                dispatch=loop.dispatch,
                should_stop=loop.stop.is_set,
                slow_plan=loop.plan,
            )
            stopped_in_s = time.monotonic() - stop_time[0]
            assert stopped_in_s < 0.05
            assert not loop.dispatched
            assert result.reason == "stopped"
            print(f"estop_to_controller_return_ms={stopped_in_s * 1000:.3f}")


def test_visual_servo_prefers_observed_target_and_caps_delta():
    from bigsmall_harness.perception import EntityState
    from bigsmall_harness.policies import PolicyGoal, PolicyRequest, VisualServoPolicy

    obs, world = Loop().observe()
    entity = EntityState(
        entity_id="cup",
        label="cup",
        position_m=(0.06, 0.08, 0.0),
        confidence=0.9,
        observed_at_s=obs.sim_time_s,
        source_camera="front",
    )
    world = world.model_copy(update={"entities": {"cup": entity}})
    req = PolicyRequest(
        observation=obs,
        world_state=world,
        task_text="move to the cup",
        goal=PolicyGoal(subgoal="approach", target_object="cup"),
    )
    policy = VisualServoPolicy(max_delta_m=0.02)
    result = policy.predict(req)
    assert result.action.delta_pose == pytest.approx((0.012, 0.016, 0))
    assert result.confidence == 0.9
    req = req.model_copy(update={"goal": PolicyGoal(subgoal="arrived", target_pose=(0.001, 0, 0))})
    assert policy.predict(req).done


def test_moveit_policy_emits_only_approved_preview_goal():
    from bigsmall_harness.policies import MoveItMotionPolicy, PolicyGoal, PolicyRequest

    obs, world = Loop().observe()
    req = PolicyRequest(
        observation=obs,
        world_state=world,
        task_text="reach",
        goal=PolicyGoal(subgoal="plan", target_pose=(0.2, 0.1, 0.1)),
    )
    previewed = []

    def preview(action):
        previewed.append(action)
        return StepFeedback(
            accepted=True,
            sim_time_s=obs.sim_time_s,
            details={"collision_validation_claimed": True, "point_count": 2},
        )

    result = MoveItMotionPolicy(plan_preview=preview).predict(req)
    assert result.action == previewed[0]
    assert result.action.target_pose == (0.2, 0.1, 0.1)


def test_http_rejects_skill_disguised_as_a_pose():
    from bigsmall_harness.policies import MockVLAPolicyServer, PolicyRequest, VLAHttpPolicyClient

    class MisbehavingServer(MockVLAPolicyServer):
        def _sample_response(self):
            return {
                "action": {"kind": "eef_pose", "target_pose": [0.2, 0, 0.2], "skill_name": "GRASP"}
            }

    observation, world_state = Loop().observe()
    request = PolicyRequest(observation=observation, world_state=world_state, task_text="advance")
    with MisbehavingServer() as server, VLAHttpPolicyClient(server.url) as policy:
        result = policy.predict(request)
        assert result.error_code == "policy_unavailable"
        assert not result.action


def test_concurrent_predictions_share_an_inflight_chunk():
    from concurrent.futures import ThreadPoolExecutor

    from bigsmall_harness.policies import MockVLAPolicyServer, PolicyRequest, VLAHttpPolicyClient

    observation, world_state = Loop().observe()
    request = PolicyRequest(observation=observation, world_state=world_state, task_text="advance")
    with MockVLAPolicyServer(delay_s=0.03) as server:
        with VLAHttpPolicyClient(server.url, timeout_s=0.2) as policy:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(policy.predict, request)
                assert server.request_received.wait(1)
                second = pool.submit(policy.predict, request)
                first_result = first.result(timeout=1)
                second_result = second.result(timeout=1)
            assert server.predict_requests == 1
            assert first_result.action.delta_pose == (0.001, 0, 0)
            assert second_result.action.delta_pose == (0.002, 0, 0)


def test_prediction_deadline_quarantines_plugin_until_worker_exits():
    from bigsmall_harness.policies import (
        DualRateController,
        FastPolicy,
        PolicyGoal,
        PolicyStepOutput,
    )

    loop = Loop()
    released = threading.Event()
    entered = threading.Event()
    finished = threading.Event()

    class BlockingPolicy(FastPolicy):
        calls = 0

        def predict(self, request):
            self.calls += 1
            entered.set()
            try:
                if self.calls == 1:
                    released.wait(2)
                return PolicyStepOutput(done=True)
            finally:
                finished.set()

    policy = BlockingPolicy()
    controller = DualRateController(policy, predict_timeout_s=0.02)
    second_controller = DualRateController(policy, predict_timeout_s=0.02)
    callbacks = {
        "observe": loop.observe,
        "dispatch": loop.dispatch,
        "should_stop": loop.stop.is_set,
        "slow_plan": loop.plan,
        "initial_goal": PolicyGoal(subgoal="advance"),
    }
    try:
        started = time.monotonic()
        result = controller.run("advance", max_steps=1, **callbacks)
        assert entered.is_set()
        assert time.monotonic() - started < 0.4
        assert result.reason == "policy_busy"
        assert result.metrics.timeouts == result.metrics.replans == 1
        assert [reason for _, reason in loop.planning] == ["timeout"]
        started = time.monotonic()
        assert controller.run("advance", **callbacks).reason == "policy_busy"
        assert second_controller.run("advance", **callbacks).reason == "policy_busy"
        assert time.monotonic() - started < 0.1
        assert policy.calls == 1
        assert not loop.dispatched
    finally:
        released.set()
        assert finished.wait(1)
    # The worker's completion callback releases the reservation after returning.
    for _ in range(20):
        result = second_controller.run("advance", **callbacks)
        if result.reason == "completed":
            break
        time.sleep(0.005)
    assert result.reason == "completed"
    assert policy.calls == 2


def test_goal_authorization_replans_instead_of_consuming_invalid_chunk():
    from bigsmall_harness.policies import (
        DualRateController,
        FastPolicy,
        PolicyGoal,
        PolicyStepOutput,
    )

    loop = Loop()

    class ChunkPolicy(FastPolicy):
        calls = 0

        def predict(self, request):
            self.calls += 1
            return PolicyStepOutput(
                action_chunk=(
                    ActionPayload(
                        action_id="first", kind="directional_delta", delta_pose=(0.001, 0, 0)
                    ),
                    ActionPayload(
                        action_id="second", kind="directional_delta", delta_pose=(0.002, 0, 0)
                    ),
                )
            )

    approvals = []

    def authorize(goal, observation, world):
        assert world.observation_id == observation.observation_id
        approvals.append(observation.observation_id)
        if len(approvals) == 2:
            return StepFeedback(
                accepted=False,
                sim_time_s=observation.sim_time_s,
                error_code="EVIDENCE_STALE",
                details={"recovery_allowed": True},
            )
        return None

    policy = ChunkPolicy()
    result = DualRateController(policy).run(
        "advance",
        observe=loop.observe,
        dispatch=loop.dispatch,
        should_stop=loop.stop.is_set,
        slow_plan=loop.plan,
        initial_goal=PolicyGoal(subgoal="advance"),
        authorize_goal=authorize,
        max_steps=3,
    )
    assert result.metrics.replans == 1
    assert [reason for _, reason in loop.planning] == ["g3_rejected"]
    assert [action.action_id for _, action in loop.dispatched] == ["first", "first"]
    assert policy.calls == 2
