import json
import math

import numpy as np
import pytest


def test_camera_axes_and_square_pixel_focal_length():
    from bigsmall_harness.integrations.robodojo.camera_geometry import (
        pixel_to_table_xyz,
        world_xyz_to_pixel,
    )

    center = (0, -0.41 + 0.548 * math.tan(math.radians(30)), 0.76)
    assert pixel_to_table_xyz(320, 240) == pytest.approx(center)
    assert world_xyz_to_pixel(*center) == pytest.approx((320, 240))
    focal = 640 * 10 / 22.212
    offset = (0.1, center[1], center[2])
    u, v = world_xyz_to_pixel(*offset)
    assert u == pytest.approx(320 + focal * 0.1 * math.cos(math.radians(30)) / 0.548)
    assert pixel_to_table_xyz(u, v) == pytest.approx(offset)
    with pytest.raises(ValueError):
        world_xyz_to_pixel(0, -0.41, 1.4)
    with pytest.raises(ValueError):
        pixel_to_table_xyz(320, -999)


def test_annotation_preserves_rgb_and_input():
    from bigsmall_harness.integrations.robodojo.camera_geometry import annotate_camera

    frame = np.full((480, 640, 3), (190, 60, 12), dtype=np.uint8)
    images = [
        annotate_camera(frame, name) for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
    ]
    for image in images:
        assert image.size == (512, 384)
        pixels = np.asarray(image)
        count = np.all(pixels == [190, 60, 12], axis=2).sum()
        assert pixels.shape[0] * pixels.shape[1] * 0.8 < count < pixels.shape[0] * pixels.shape[1]
    assert np.all(frame == [190, 60, 12])


def test_probe_reports_actual_endpoint_error_and_gripper_cycles(tmp_path):
    from bigsmall_harness.integrations.robodojo.probe import EEProbe

    state = {
        f"{arm}_ee_pose": np.array([x, -0.2, 0.9, 0.5, 0.5, 0.5, 0.5])
        for arm, x in (("left", -0.22), ("right", 0.22))
    }
    state.update({f"{arm}_ee_joint_state": [1.0] for arm in ("left", "right")})
    frame = np.full((480, 640, 3), (100, 90, 80), np.uint8)
    obs = {
        "state": state,
        "vision": {k: {"color": frame} for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
    }
    probe = EEProbe(tmp_path)
    probe.update_obs(obs)
    for segment in range(4):
        chunk = probe.get_action()
        assert 15 <= len(chunk) <= 20
        for action in chunk:
            for arm in ("left", "right"):
                assert np.linalg.norm(action[f"{arm}_ee_pose"][3:]) == pytest.approx(1)
                assert 0 <= action[f"{arm}_ee_joint_state"][0] <= 1
        if segment in (1, 3):
            arm = "left" if segment == 1 else "right"
            openings = [a[f"{arm}_ee_joint_state"][0] for a in chunk]
            assert min(openings) == 0 and openings[-1] == 1
        state = dict(chunk[-1])
        if segment == 3:
            state["right_ee_pose"] = state["right_ee_pose"].copy()
            state["right_ee_pose"][0] += 0.02
        probe.update_obs({**obs, "state": state})
    probe.get_action()
    summary = json.loads((tmp_path / "ee_probe_summary.json").read_text())
    assert summary["vlm_calls"] == 0 and not summary["tracking_passed"]
    assert summary["segments"][-1]["right_error_m"] == pytest.approx(0.02, abs=1e-6)
    assert len(list((tmp_path / "ee_probe_frames").glob("*_cam_*.png"))) == 9


def test_client_ik_counter_only_records_status_and_restores_solver(tmp_path):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    source = Path(__file__).parents[1] / "integrations/robodojo/xpolicy/ik_status.py"
    spec = importlib.util.spec_from_file_location("ik_status", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def original(control):
        calls.append(control)
        return control

    manager = SimpleNamespace(solve_ik=original)
    with pytest.raises(RuntimeError), module.count_solver_status(manager, tmp_path):
        for status in ("Success", "Fail"):
            payload = {"status": status, "other": object()}
            assert manager.solve_ik(payload) is payload
        raise RuntimeError("episode interrupted")
    assert len(calls) == 2 and manager.solve_ik is original
    assert json.loads((tmp_path / "client_ik.json").read_text()) == {
        "ik_calls": 2,
        "ik_successes": 1,
        "ik_rejections": 1,
    }
