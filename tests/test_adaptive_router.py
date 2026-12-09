from types import SimpleNamespace

from bigsmall_harness.policies.adaptive_router import AdaptiveRouterPolicy


def obs(entities=None, confidence=0.9):
    return SimpleNamespace(
        metadata={
            "online_entities": entities
            if entities is not None
            else {
                "red": {"confidence": confidence},
                "blue": {"confidence": confidence},
            }
        },
        active_effects={},
    )


def test_simple_task_stays_local() -> None:
    policy = AdaptiveRouterPolicy()
    features = policy.extract(scene_id="S-A2", instruction="把红色方块放进绿区", observation=obs())
    decision = policy.decide_initial(features)
    assert decision.tier == "local"


def test_multi_object_relative_stack_escalates() -> None:
    policy = AdaptiveRouterPolicy()
    entities = {f"o{i}": {"confidence": 0.9} for i in range(8)}
    features = policy.extract(
        scene_id="S-A1",
        instruction="先把蓝色叠在红色上面，再把黄色放到左边，不要动橙色",
        observation=obs(entities),
    )
    decision = policy.decide_initial(features)
    assert decision.tier == "cloud"
    assert decision.complexity >= policy.offload_threshold


def test_low_confidence_escalates() -> None:
    policy = AdaptiveRouterPolicy()
    features = policy.extract(
        scene_id="S-A2", instruction="抓红块", observation=obs(confidence=0.2)
    )
    assert policy.decide_initial(features).tier == "cloud"


def test_local_schema_reject_escalates() -> None:
    policy = AdaptiveRouterPolicy()
    decision = policy.decide_escalation(
        tier="local",
        schema_valid=False,
        ledger_valid=True,
        effect_failed=False,
        residual_improvement=None,
        consecutive_failures=0,
    )
    assert decision.tier == "cloud"


def test_early_escalation_on_slow_residual() -> None:
    policy = AdaptiveRouterPolicy(early_escalation_residual_ratio=0.65)
    decision = policy.decide_escalation(
        tier="local",
        schema_valid=True,
        ledger_valid=True,
        effect_failed=False,
        residual_improvement=0.2,
        consecutive_failures=1,
    )
    assert decision.tier == "cloud"
    assert decision.early_escalation


def test_cloud_stays_cloud() -> None:
    policy = AdaptiveRouterPolicy()
    decision = policy.decide_escalation(
        tier="cloud",
        schema_valid=False,
        ledger_valid=False,
        effect_failed=True,
        residual_improvement=0.0,
        consecutive_failures=9,
    )
    assert decision.tier == "cloud"


def test_bimanual_low_confidence_uses_local_latency_path() -> None:
    policy = AdaptiveRouterPolicy()
    features = policy.extract(
        scene_id="S-D1", instruction="双臂同时分拣", observation=obs(confidence=0.4)
    )
    assert features.bimanual_coupling
    assert policy.decide_initial(features).tier == "local"
