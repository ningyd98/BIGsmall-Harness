from bigsmall_harness.runtime.generalized_planner import MethodScenePlanner, VisionPlan


def _plan(source: str) -> VisionPlan:
    return VisionPlan(
        actions=({"skill": "SCAN", "params": {}},),
        rationale="test",
        source=source,  # type: ignore[arg-type]
        provider="test",
        prompt_tokens=100,
        completion_tokens=20,
        wall_s=0.1,
        images_sent=1,
        overlay_applied=False,
        camera_ids=("overhead_rgbd",),
        calls=1,
        parse_errors=0,
    )


def test_m8_cloud_accounting_never_charges_local_plan() -> None:
    planner = MethodScenePlanner(method="M8", use_cloud=True, adaptive_router=True)
    planner._account_plan(_plan("edge_vlm"))
    assert planner.cloud_requests == 0
    assert planner.edge_requests == 1
    planner._account_plan(_plan("cloud_vlm"))
    assert planner.cloud_requests == 1
    assert planner.edge_requests == 1
    assert planner._max_cloud_calls_per_episode == 1
