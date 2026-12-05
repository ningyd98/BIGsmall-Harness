"""Stage 3：Dual-Franka 三视角双臂场景、胶囊安全盾与并行执行器。"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

pytest.importorskip("mujoco")

from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter  # noqa: E402
from bigsmall_harness.middleware.safety_shield import (  # noqa: E402
    Capsule,
    capsule_distance,
    preflight_dual_arm,
)
from bigsmall_harness.schemas import ActionPayload  # noqa: E402
from bigsmall_harness.skills.bimanual_executor import (  # noqa: E402
    BimanualExecutor,
    BranchResult,
    LexicographicLock,
    MaintenanceInvariant,
)


def _adapter(scene_id: str, seed: int) -> GeneralizedMujocoAdapter:
    adapter = GeneralizedMujocoAdapter()
    adapter.start_episode(task_id=scene_id, seed=seed, episode_id=f"v13-{scene_id}")
    return adapter


@pytest.mark.generalized_mujoco
def test_s_d1_parallel_dag_sort_has_zero_arm_collisions() -> None:
    adapter = _adapter("S-D1", 2026128700)
    try:
        observation = adapter.observe()
        assert len(observation.cameras) == 3
        assert {camera.camera_id for camera in observation.cameras} == {
            "overhead_rgbd",
            "left_wrist_rgb",
            "right_wrist_rgb",
        }
        feedback = adapter.step(
            ActionPayload(action_id="sort", kind="skill", skill_name="BIMANUAL_SORT", params={})
        )
        assert feedback.accepted, (feedback.error_code, feedback.message)
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["arm_collisions"] == 0
        assert offline.native_metrics["parallel_rounds"] == 2
        assert not offline.safety_violation
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_d2_support_invariant_with_deterministic_slip() -> None:
    adapter = _adapter("S-D2", 2026128720)
    try:
        feedback = adapter.step(
            ActionPayload(
                action_id="support", kind="skill", skill_name="BIMANUAL_SUPPORT", params={}
            )
        )
        assert feedback.accepted, (feedback.error_code, feedback.message)
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["red_in_bowl"]
        assert offline.native_metrics["support_held"]
        assert offline.native_metrics["slip_events"] == 1
        assert offline.native_metrics["support_violation"] is False
        assert offline.native_metrics["arm_collisions"] == 0
    finally:
        adapter.close()


@pytest.mark.generalized_mujoco
def test_s_d3_moka_handover_and_right_far_placement() -> None:
    adapter = _adapter("S-D3", 2026128740)
    try:
        feedback = adapter.step(
            ActionPayload(
                action_id="handover", kind="skill", skill_name="BIMANUAL_HANDOVER", params={}
            )
        )
        assert feedback.accepted, (feedback.error_code, feedback.message)
        offline = adapter.evaluate_offline()
        assert offline.physical_success, offline.failure_reason
        assert offline.native_metrics["handover_alignment_m"] <= 0.008
        assert offline.native_metrics["handover_misaligned"] is False
        assert offline.native_metrics["moka_global_ids"] == [1, 2]
        assert offline.native_metrics["rod_goal_error_m"] <= 0.075
        assert offline.native_metrics["arm_collisions"] == 0
    finally:
        adapter.close()


def test_capsule_distance_and_one_centimetre_preflight() -> None:
    left = (Capsule((0.0, 0.0, 0.2), (0.2, 0.0, 0.2), 0.02),)
    right_safe = (Capsule((0.0, 0.12, 0.2), (0.2, 0.12, 0.2), 0.02),)
    right_close = (Capsule((0.0, 0.02, 0.2), (0.2, 0.02, 0.2), 0.02),)
    right_handover = (Capsule((0.0, 0.065, 0.2), (0.2, 0.065, 0.2), 0.02),)
    assert capsule_distance(left[0], right_safe[0]) == pytest.approx(0.08, abs=1e-6)
    safe, minimum = preflight_dual_arm(
        left_current=left,
        right_current=right_safe,
        left_target=left,
        right_target=right_safe,
    )
    assert safe and minimum >= 0.04
    safe_close, minimum_close = preflight_dual_arm(
        left_current=left,
        right_current=right_safe,
        left_target=left,
        right_target=right_close,
    )
    assert safe_close is False
    assert minimum_close <= 0.04
    assert not preflight_dual_arm(
        left_current=left,
        right_current=right_safe,
        left_target=left,
        right_target=right_close,
        handover=True,
    )[0]
    handover_ok, handover_minimum = preflight_dual_arm(
        left_current=left,
        right_current=right_safe,
        left_target=left,
        right_target=right_handover,
        handover=True,
    )
    assert handover_ok and handover_minimum >= 0.02
    assert capsule_distance(left[0], right_close[0]) == pytest.approx(-0.02, abs=1e-6)


def test_lexicographic_lock_and_maintenance_invariant_redteam() -> None:
    lock = LexicographicLock(lease_s=0.5)
    acquired = lock.acquire(("basket", "left", "right"), owner="both")
    assert acquired == ("basket", "left", "right")
    lock.release(acquired)
    assert lock.acquire(("right", "left"), owner="left") == ("left", "right")
    lock.release(("left", "right"))

    invariant = MaintenanceInvariant("left", "bowl", "左臂持续稳持")
    invariant.start()
    assert invariant.check({"left": "bowl"})
    assert not invariant.check({"left": None})
    assert invariant.violations == 1
    invariant.release()
    assert invariant.check({"left": None})


def test_bimanual_executor_stops_downstream_branch_on_failure() -> None:
    executor = BimanualExecutor()
    calls: list[str] = []

    def left() -> BranchResult:
        calls.append("left")
        return BranchResult("left", False, "grasp lost")

    def right() -> BranchResult:
        calls.append("right")
        return BranchResult("right", True, "released")

    results = executor.run_branches({"left": left, "right": right})
    assert calls == ["left"]
    assert results["left"].ok is False
    assert results["right"].ok is False
    assert results["right"].detail == "preempted"
