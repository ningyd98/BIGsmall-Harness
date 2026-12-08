from bigsmall_harness.policies.adaptive_router import AdaptiveRouterPolicy
from bigsmall_harness.policies.wrist_fine_align import WristFineAlignController
from bigsmall_harness.skills.bimanual_corridor import (
    BimanualCorridorScheduler,
    CorridorRequest,
)


def test_wrist_fine_alignment_is_bounded_and_confidence_gated() -> None:
    ctl = WristFineAlignController(max_step_m=0.025)
    offset = ctl.from_pixels(
        target_uv=(192.0, 144.0),
        observed_uv=(250.0, 160.0),
        image_size=(384, 288),
        confidence=0.9,
    )
    assert abs(offset.dx_m) <= 0.025
    assert abs(offset.dy_m) <= 0.025
    assert offset.clamped
    low = ctl.from_pixels(
        target_uv=(192.0, 144.0),
        observed_uv=(250.0, 160.0),
        image_size=(384, 288),
        confidence=0.1,
    )
    assert low.dx_m == 0.0 and low.dy_m == 0.0


def test_corridor_priority_and_release() -> None:
    sched = BimanualCorridorScheduler(stagger_s=0.1)
    ordered = sched.sequence(
        [
            CorridorRequest(2, "right", "center_basket"),
            CorridorRequest(1, "left", "center_basket"),
        ]
    )
    assert [item.arm for item in ordered] == ["left", "right"]
    assert sched.reservations["center_basket"] == "left"
    assert not sched.acquire(zone="center_basket", arm="right")
    sched.release(zone="center_basket", arm="left")
    assert sched.acquire(zone="center_basket", arm="right")


def test_d1_router_uses_bimanual_local_latency_path() -> None:
    policy = AdaptiveRouterPolicy()
    features = policy.extract(
        scene_id="S-D1",
        instruction="双臂同时完成两轮分拣",
        observation=type("O", (), {"metadata": {"online_entities": {}}, "active_effects": {}})(),
    )
    assert features.bimanual_coupling
    decision = policy.decide_initial(features)
    assert decision.tier == "local"
    assert "bimanual_local_latency" in decision.reason


def test_s_d1_standard_20_seeds_reaches_85_percent_with_zero_collisions() -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
    from bigsmall_harness.schemas import ActionPayload

    successes = 0
    collisions = 0
    for seed in [2026128700 + index for index in range(20)]:
        adapter = GeneralizedMujocoAdapter()
        adapter.start_episode(task_id="S-D1", seed=seed, episode_id=f"sd1-{seed}")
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
        successes += int(evaluation.physical_success)
        collisions += int(evaluation.native_metrics.get("arm_collisions", 0))
        adapter.close()
    assert successes >= 17
    assert collisions == 0
