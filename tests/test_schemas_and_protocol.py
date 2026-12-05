from __future__ import annotations

from pathlib import Path

import pytest

from bigsmall_harness.envs.fake_env import FakeManipulationAdapter
from bigsmall_harness.protocols import (
    BenchmarkHttpServer,
    HttpBenchmarkClient,
    InProcessBenchmarkClient,
    SubprocessBenchmarkHost,
)
from bigsmall_harness.schemas import (
    ActionPayload,
    ObservationPayload,
    export_json_schemas,
)


def test_export_json_schemas_creates_v13_scene_contracts(tmp_path: Path) -> None:
    written = export_json_schemas(tmp_path)
    assert set(written) == {
        "benchmark_manifest.v1.json",
        "interaction_envelope.v1.json",
        "episode_result.v1.json",
        "scene_spec.v1.json",
        "scene_suite.v1.json",
        "episode_metrics.v1.json",
    }
    for path in written.values():
        assert path.is_file()
        assert path.stat().st_size > 100


def test_dev_schemas_adds_app_and_studio_contracts(tmp_path: Path) -> None:
    from bigsmall_harness.cli import main

    assert main(["dev", "schemas", "--output", str(tmp_path)]) == 0
    assert {
        "app_spec.v1.json",
        "mission_record.v1.json",
        "embodiment_capabilities.v1.json",
        "skill_spec.v1.json",
        "policy_request.v1.json",
        "world_state.v1.json",
        "studio_event.v1.json",
        "benchmark_manifest.v1.json",
    } <= {path.name for path in tmp_path.iterdir()}


def test_observation_payload_rejects_ground_truth_fields() -> None:
    with pytest.raises(Exception):  # noqa: B017
        ObservationPayload.model_validate(
            {
                "observation_id": "obs-1",
                "episode_id": "ep-1",
                "step_index": 0,
                "sim_time_s": 0.0,
                "wall_time_s": 0.0,
                "context_hash": "abc123",
                "object_position_m": [0.4, 0.0, 0.04],
            }
        )


def test_inprocess_client_completes_pick_place_episode() -> None:
    client = InProcessBenchmarkClient(FakeManipulationAdapter())
    manifest = client.manifest()
    assert manifest.benchmark == "fake_manipulation"
    assert len(manifest.canonical_sha256()) == 64

    obs = client.start_episode(task_id="fake_pick_place", seed=2, episode_id="ep-inproc")
    assert obs.sim_time_s == 0.0
    xy = obs.metadata["estimated_target_xy"]

    fb1 = client.step(
        "ep-inproc",
        ActionPayload(
            action_id="a1",
            kind="eef_pose",
            skill_name="APPROACH",
            target_pose=(xy[0], xy[1], 0.05),
            expected_duration_s=0.5,
        ),
    )
    assert fb1.accepted
    fb2 = client.step(
        "ep-inproc",
        ActionPayload(action_id="a2", kind="skill", skill_name="GRASP", expected_duration_s=0.5),
    )
    assert fb2.observation is not None
    assert fb2.observation.active_effects["holding_object"] is True

    fb3 = client.step(
        "ep-inproc",
        ActionPayload(
            action_id="a3",
            kind="eef_pose",
            skill_name="PLACE",
            target_pose=(0.40, 0.12, 0.05),
            expected_duration_s=0.5,
        ),
    )
    assert fb3.done is True
    ev = client.stop_episode("ep-inproc")
    assert ev.physical_success is True
    assert ev.score == 1.0
    client.close()


def test_http_service_enforces_token_and_advances_world_clock_on_hold() -> None:
    server = BenchmarkHttpServer(
        FakeManipulationAdapter(target_drift_m_s=0.02),
        auth_token="secret-tok",
    )
    url = server.start_background()
    try:
        bad_client = HttpBenchmarkClient(url, auth_token="wrong-tok")
        with pytest.raises(RuntimeError, match="HTTP 401"):
            bad_client.manifest()

        client = HttpBenchmarkClient(url, auth_token="secret-tok")
        assert client.health()["status"] == "ok"
        obs0 = client.start_episode(task_id="fake_pick_place", seed=0, episode_id="ep-http")
        y0 = obs0.metadata["estimated_target_xy"][1]
        fb = client.hold("ep-http", 1.5)
        assert fb.sim_time_s == pytest.approx(1.5)
        assert fb.observation is not None
        assert fb.observation.metadata["estimated_target_xy"][1] == pytest.approx(
            y0 + 0.03, abs=1e-4
        )
        bounds = client.query("ep-http", "workspace_bounds")
        assert bounds["x"] == [0.1, 0.8]
    finally:
        server.close()


def test_subprocess_benchmark_host_isolated_roundtrip() -> None:
    with SubprocessBenchmarkHost(
        "bigsmall_harness.envs.fake_env:FakeManipulationAdapter",
        adapter_kwargs={"target_drift_m_s": 0.01},
        startup_timeout_s=20.0,
    ) as client:
        manifest = client.manifest()
        assert manifest.benchmark == "fake_manipulation"
        obs = client.start_episode(task_id="fake_pick_place", seed=1, episode_id="ep-sub")
        assert obs.episode_id == "ep-sub"
        fb = client.hold("ep-sub", 0.5)
        assert fb.sim_time_s == pytest.approx(0.5)
        ev = client.stop_episode("ep-sub")
        assert ev.physical_success is False
