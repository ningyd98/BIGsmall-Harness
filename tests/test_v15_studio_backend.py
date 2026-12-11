"""Exercise the everyday Studio API against the local MuJoCo scene runtime."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.drivers import DriverRegistry
from bigsmall_harness.studio.server import create_studio_app
from bigsmall_harness.studio.v13_console import register_v13_routes

os.environ.setdefault("MUJOCO_GL", "egl")

_SCENES = (
    ("S-F1", "笔记本翻盖", 2026128800, "APPROACH_LIP", "lid_angle_deg", "HINGE_STALL"),
    ("S-F2", "水壶倒水", 2026128820, "GRASP_HANDLE", "beads_in_target_ratio", "CUP_SHIFT"),
    ("S-F3", "插插座", 2026128840, "PICK_PLUG", "plug_insertion_depth_m", "SOCKET_JAM"),
    ("S-F1b", "双臂翻盖", 2026128860, "STABILIZE_BASE", "lid_angle_deg", "BASE_SLIP"),
    ("S-F2b", "双臂倒水", 2026128880, "STABILIZE_BASE", "spill_ratio", "CUP_SHIFT"),
    ("S-F3b", "双臂插电", 2026128900, "STABILIZE_BASE", "base_slip_m", "SOCKET_JAM"),
)


@pytest.fixture
def console_client() -> Iterator[TestClient]:
    pytest.importorskip("mujoco")
    app = FastAPI()
    console = register_v13_routes(app)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        console.close()


def test_studio_catalog_exposes_all_everyday_scenes(console_client: TestClient) -> None:
    catalog = console_client.get("/api/v13/scenes").raise_for_status().json()
    assert catalog["stage"] == "simulation"
    assert len(catalog["scenes"]) == 15
    for scene_id, label, _, _, _, fault in _SCENES:
        item = next(item for item in catalog["scenes"] if item["scene_id"] == scene_id)
        assert item["label"] == label
        assert item["everyday"] is True
        assert item["family"] == ("dual_arm" if scene_id.endswith("b") else "single_arm")
        assert fault in {option["fault_type"] for option in item["faults"]}


@pytest.mark.parametrize(("scene_id", "_label", "seed", "skill", "metric", "fault"), _SCENES)
def test_everyday_reset_step_sensor_and_physical_metrics(
    console_client: TestClient,
    scene_id: str,
    _label: str,
    seed: int,
    skill: str,
    metric: str,
    fault: str,
) -> None:
    reset = console_client.post("/api/v13/reset", json={"scene_id": scene_id, "seed": seed})
    state = reset.raise_for_status().json()
    assert state["next_skill"] == skill
    if scene_id in {"S-F3", "S-F3b"}:
        assert state["free_socket_id"] in {"slot_a", "slot_b"}
    if scene_id in {"S-F1", "S-F3"}:
        result = console_client.post("/api/v13/fault", json={"fault_type": fault})
        assert result.raise_for_status().json()["result"] == {"applied": True, "fault_type": fault}
    result = console_client.post("/api/v13/step", json={"skill": skill})
    after = result.raise_for_status().json()
    assert after["sim_time_s"] > state["sim_time_s"]
    assert after["wrist_wrench_nm"] != state["wrist_wrench_nm"]
    assert after["wrist_force_n"] == pytest.approx(math.hypot(*after["wrist_wrench_nm"][:3]))
    assert after["wrist_torque_nm"] == pytest.approx(math.hypot(*after["wrist_wrench_nm"][3:]))
    assert (after["secondary_wrist_wrench_nm"] is not None) == scene_id.endswith("b")
    if scene_id.endswith("b"):
        assert len(after["secondary_wrist_wrench_nm"]) == 6
        assert after["secondary_wrist_force_n"] == pytest.approx(
            math.hypot(*after["secondary_wrist_wrench_nm"][:3])
        )
    sensors = console_client.get("/api/v13/state").raise_for_status().json()
    assert sensors == after
    evaluation = console_client.post("/api/v13/evaluate").raise_for_status().json()
    assert after["physical_metrics"][metric] == evaluation["native_metrics"][metric]
    if scene_id in {"S-F1", "S-F3"}:
        assert fault in evaluation["native_metrics"]["disturbances_applied"]


@pytest.mark.parametrize("stage", ("dry_run", "shadow", "supervised", "guarded_auto"))
def test_non_simulation_everyday_fault_denied_before_body(stage: str, tmp_path: Path) -> None:
    spec = AppSpec.model_validate({"stage": stage, "session_root": tmp_path})
    driver = DriverRegistry(discover=False).create("fake_arm", stage="simulation")
    embodied = EmbodiedApp(spec, driver=driver)
    client = TestClient(create_studio_app(embodied))
    catalog = client.get("/api/v13/scenes").raise_for_status().json()
    assert catalog["stage"] == stage
    assert all(not scene.get("faults") for scene in catalog["scenes"])
    for name in ("HINGE_STALL", "BASE_SLIP", "CUP_SHIFT", "SOCKET_JAM"):
        response = client.post("/api/v13/fault", json={"fault_type": name, "stage": "simulation"})
        assert response.status_code == 403
    response = client.post(
        "/api/v13/fault/", content=b"{", headers={"origin": "https://outside.invalid"}
    )
    assert response.status_code == 403
    audit = embodied.events.since(0)
    assert len(audit) == 5
    assert all(event.type == "sim_operation_blocked" for event in audit)
    assert all(event.payload["operation"] == "v13_fault_injection" for event in audit)
    assert client.get("/api/v13/state").json()["observation"] is None
    assert driver.health().connected is False


def test_export_rerun_contains_current_episode(console_client: TestClient, tmp_path: Path) -> None:
    pytest.importorskip("rerun")
    assert console_client.get("/api/v13/export-rerun").status_code == 409
    reset = console_client.post("/api/v13/reset", json={"scene_id": "S-F2", "seed": 2026128820})
    reset.raise_for_status()
    console_client.post("/api/v13/step", json={"skill": "GRASP_HANDLE"}).raise_for_status()

    result = console_client.get("/api/v13/export-rerun").raise_for_status()
    assert result.headers["content-disposition"].endswith('studio-v13-S-F2-2026128820.rrd"')
    assert result.headers["content-type"] == "application/octet-stream"
    assert result.content.startswith((b"RRF2", b"RRF1"))
    assert len(result.content) > 10_000
    rerun = Path(sys.executable).with_name("rerun")
    if rerun.is_file():
        recording = tmp_path / "episode.rrd"
        recording.write_bytes(result.content)
        subprocess.run([rerun, "rrd", "verify", recording], check=True, capture_output=True)
        stats = subprocess.run(
            [rerun, "rrd", "stats", recording], check=True, capture_output=True, text=True
        ).stdout
        assert "/cameras/overhead_rgbd" in stats
        assert "/wrist/single/Fx_N" in stats
        assert "/physics/beads_in_target_ratio" in stats


def test_studio_cup_shift_waits_for_real_pour(console_client: TestClient) -> None:
    reset = console_client.post("/api/v13/reset", json={"scene_id": "S-F2", "seed": 2026128821})
    reset.raise_for_status()
    scheduled = console_client.post("/api/v13/fault", json={"fault_type": "CUP_SHIFT"})
    reply = scheduled.raise_for_status().json()
    assert reply["result"] == {"applied": False, "queued": True, "fault_type": "CUP_SHIFT"}
    assert reply["state"]["queued_faults"] == ["CUP_SHIFT"]
    assert reply["state"]["applied_disturbances"] == []

    for name in ("GRASP_HANDLE", "ALIGN_SPOUT"):
        response = console_client.post("/api/v13/step", json={"skill": name})
        state = response.raise_for_status().json()
        assert state["last_result"]["accepted"], state["last_result"]
        assert state["queued_faults"] == ["CUP_SHIFT"]
        assert state["applied_disturbances"] == []
        assert state["physical_metrics"]["cup_displacement_m"] < 0.001

    poured = console_client.post("/api/v13/step", json={"skill": "POUR_LIQUID"})
    state = poured.raise_for_status().json()
    assert state["queued_faults"] == []
    assert state["applied_disturbances"] == ["CUP_SHIFT"]
    assert state["physical_metrics"]["cup_displacement_m"] > 0.010


def test_studio_shows_genuine_force_shield_block(console_client: TestClient) -> None:
    reset = console_client.post("/api/v13/reset", json={"scene_id": "S-F1"})
    assert reset.raise_for_status().json()["ft_shield"]["alert"] is False
    grasped = console_client.post("/api/v13/step", json={"skill": "APPROACH_LIP"})
    assert grasped.raise_for_status().json()["last_result"]["accepted"] is True
    console_client.post("/api/v13/fault", json={"fault_type": "HINGE_STALL"}).raise_for_status()
    opened = console_client.post(
        "/api/v13/step", json={"skill": "HINGE_OPEN_ARC", "params": {"target_angle_deg": 128.0}}
    )
    state = opened.raise_for_status().json()
    assert state["last_result"]["error_code"] == "FORCE_LIMIT_EXCEEDED"
    assert state["ft_shield"] == {
        "alert": True,
        "blocks": 1,
        "reason": "FORCE_LIMIT_EXCEEDED",
        "force_limit_n": 18.0,
        "torque_limit_nm": 3.5,
    }
    assert state["physical_metrics"]["peak_wrist_force_n"] > 18.0
    assert console_client.get("/api/v13/state").json()["ft_shield"] == state["ft_shield"]
