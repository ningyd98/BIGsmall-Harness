from bigsmall_harness.fleet import FleetBudgetGovernor, FleetGateway, SemanticPlanCache


def test_semantic_cache_hit_and_ttl() -> None:
    cache = SemanticPlanCache(ttl_s=10)
    assert cache.get(scene_signature="s", instruction=" Pick  red ") is None
    cache.put(scene_signature="s", instruction="pick red", plan="plan", now=1.0)
    assert cache.get(scene_signature="s", instruction=" Pick  red ", now=2.0) == "plan"
    assert cache.get(scene_signature="s", instruction="pick red", now=20.0) is None


def test_governor_degrades_at_budget_and_vram() -> None:
    gov = FleetBudgetGovernor(hourly_cap_usd=1.0, daily_cap_usd=2.0)
    assert gov.can_cloud(vram_used_gb=1.0)
    gov.charge(cost_usd=1.0)
    assert not gov.can_cloud(vram_used_gb=1.0)
    gov2 = FleetBudgetGovernor(hourly_cap_usd=10.0, daily_cap_usd=20.0, vram_high_watermark_gb=12.0)
    assert not gov2.can_cloud(vram_used_gb=13.0)
    assert gov2.local_degraded == 1


def test_gateway_4_8_10_robot_baseline() -> None:
    for robots in (4, 8, 10):
        gateway = FleetGateway(robots=robots)
        for index in range(40):
            gateway.submit(
                task_id=f"t{index}",
                robot_id=f"robot-{index % robots + 1:02d}",
                urgency=float(index % 3),
                complexity=0.7 if index % 5 == 0 else 0.3,
                instruction="pick and place",
                scene_signature=f"scene-{index % 3}",
            )
        metrics = gateway.metrics()
        assert metrics["robots"] == robots
        assert metrics["cache_hit_rate"] >= 0.0
