import json
import time
from pathlib import Path
from typing import Any

import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp, HitlDecision

_WORKSTATION = Path(__file__).resolve().parents[1] / "apps/tabletop_arm_workstation/app.yaml"
_PICK = "把目标物体搬到目标区"


def _event_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]


def _write_replay_log(path: Path, events: list[dict[str, Any]]) -> None:
    with (path / "events.jsonl").open("w", encoding="utf-8") as output:
        for index, event in enumerate(events, start=1):
            output.write(json.dumps({**event, "sequence": index}, ensure_ascii=False) + "\n")


def _record_disturbed_session(root: Path) -> Path:
    profile = _WORKSTATION.parent / "profiles/perturbation.yaml"
    spec = AppSpec.from_yaml(_WORKSTATION, profile=profile).model_copy(
        update={"session_root": root}
    )
    app = EmbodiedApp(spec, source_path=_WORKSTATION)
    app.start()
    try:
        pick = app.submit_mission(_PICK)
        deadline = time.monotonic() + 5
        last_request = None
        decisions = 0
        while time.monotonic() < deadline:
            if app.missions.get(pick.mission_id).status == "SUCCEEDED":
                break
            for request in app.hitl.pending():
                if request.request_id != last_request:
                    app.hitl.resolve(request.request_id, HitlDecision(decision="approve"))
                    last_request = request.request_id
                    decisions += 1
            time.sleep(0.01)
        assert decisions == 3
        assert app.missions.wait(pick.mission_id, 1).status == "SUCCEEDED"
        skill = app.invoke_skill("scan_workspace", {"planning_target_m": [0.05, 0, 0.4]})
        assert app.missions.wait(skill.mission_id, 5).status == "FAILED"
    finally:
        app.stop()
    return app.events.session_dir


def test_inspect_session_locates_g3_and_safety_in_event_order(tmp_path: Path) -> None:
    from bigsmall_harness.replay.session_replay import inspect_session

    source = _record_disturbed_session(tmp_path)
    report = inspect_session(source)

    assert report["session_id"] == source.name
    assert report["event_count"] == len(report["timeline"])
    assert report["first_failure"]["sequence"] == report["first_g3_block"]["sequence"]
    assert report["first_g3_block"]["payload"]["code"] == "context_mismatch"
    assert report["first_safety_block"]["payload"]["code"] == "WORKSPACE_BOUND_EXCEEDED"
    assert report["first_g3_block"]["sequence"] < report["first_safety_block"]["sequence"]
    assert [mission["status"] for mission in report["missions"]] == ["SUCCEEDED", "FAILED"]


def test_sim_repro_runs_the_logged_task_approvals_and_perturbations(tmp_path: Path) -> None:
    from bigsmall_harness.replay.session_replay import inspect_session, reproduce_session

    source = _record_disturbed_session(tmp_path / "original")
    original = (source / "events.jsonl").read_bytes()
    replay = reproduce_session(source, tmp_path / "replays")
    destination = Path(replay["session_dir"])

    assert replay["source_session_id"] == source.name
    assert replay["session_id"] == destination.name != source.name
    assert destination.parent == tmp_path / "replays"
    assert replay["seed"] == 2
    assert replay["disturbances"] == {
        "shift_once_before_grasp_m": 0.012,
        "slip_on_first_grasp": True,
    }
    assert [mission["status"] for mission in replay["missions"]] == ["SUCCEEDED", "FAILED"]
    assert replay["missions"][0]["instruction"] == _PICK
    assert (source / "events.jsonl").read_bytes() == original

    report = inspect_session(destination)
    assert report["first_g3_block"]["payload"]["code"] == "context_mismatch"
    assert report["first_safety_block"]["payload"]["code"] == "WORKSPACE_BOUND_EXCEEDED"
    assert report["event_counts"]["hitl_resolved"] == 3
    assert report["event_counts"]["action_dispatch"] > 0


def test_sim_repro_missing_approval_stops_before_dispatch(tmp_path: Path) -> None:
    from bigsmall_harness.replay.session_replay import reproduce_session

    app = EmbodiedApp(
        AppSpec.model_validate(
            {"session_root": tmp_path / "original", "hitl": {"require_all_actions": True}}
        )
    )
    app.start()
    try:
        mission = app.submit_mission("保持姿态")
        deadline = time.monotonic() + 5
        while not app.hitl.pending() and time.monotonic() < deadline:
            time.sleep(0.01)
        (request,) = app.hitl.pending()
        app.hitl.resolve(request.request_id, HitlDecision(decision="approve"))
        assert app.missions.wait(mission.mission_id, 5).status == "SUCCEEDED"
    finally:
        app.stop()
    source = app.events.session_dir
    rows = _event_rows(source)
    _write_replay_log(source, [row for row in rows if row["type"] != "hitl_resolved"])
    replay = reproduce_session(source, tmp_path / "replays")

    assert replay["missions"][0]["status"] != "SUCCEEDED"
    events = _event_rows(Path(replay["session_dir"]))
    assert "replay_hitl_blocked" in {event["type"] for event in events}
    assert not any(event["type"] == "action_dispatch" for event in events)


def test_sim_repro_does_not_load_code_referenced_by_logs(tmp_path: Path) -> None:
    from bigsmall_harness.replay.session_replay import reproduce_session

    app = EmbodiedApp(AppSpec(session_root=tmp_path / "original"))
    try:
        assert app.run_once("保持姿态", timeout_s=5).status == "SUCCEEDED"
    finally:
        app.stop()
    source = app.events.session_dir
    code = tmp_path / "untrusted_skills.py"
    marker = tmp_path / "executed"
    code.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n", encoding="utf-8")
    rows = _event_rows(source)
    rows[0]["payload"]["app"]["skill_file"] = str(code)
    _write_replay_log(source, rows)

    with pytest.raises(ValueError, match="--app"):
        reproduce_session(source, tmp_path / "replays")
    assert not marker.exists()


def test_inspect_session_rejects_event_file_outside_session_path(tmp_path: Path) -> None:
    from bigsmall_harness.replay.session_replay import inspect_session

    outside = tmp_path / "outside.jsonl"
    outside.touch()
    session = tmp_path / "source"
    session.mkdir()
    (session / "events.jsonl").symlink_to(outside)

    with pytest.raises(ValueError, match="events.jsonl"):
        inspect_session(session)


def test_replay_cli_exports_a_training_trajectory_and_freezes_reflection(
    tmp_path: Path, capsys
) -> None:
    from bigsmall_harness.cli import main
    from bigsmall_harness.icl import verify_package

    source = _record_disturbed_session(tmp_path / "original")
    assert main(["replay", "inspect", str(source)]) == 0
    evidence = json.loads(capsys.readouterr().out)
    assert evidence["first_g3_block"] and evidence["first_safety_block"]

    assert (
        main(["replay", "sim-repro", str(source), "--output-root", str(tmp_path / "replay")]) == 0
    )
    replayed = json.loads(capsys.readouterr().out)
    assert [mission["status"] for mission in replayed["missions"]] == ["SUCCEEDED", "FAILED"]

    dataset = tmp_path / "dataset"
    assert (
        main(
            ["replay", "export-lerobot", str(source), "--output", str(dataset), "--format", "jsonl"]
        )
        == 0
    )
    for name in ("info.json", "tasks.jsonl", "episodes.jsonl"):
        assert (dataset / "meta" / name).is_file()
    assert list((dataset / "data").glob("chunk-000/episode_*.jsonl"))
    assert list(dataset.rglob("*.png"))

    report = tmp_path / "reflection.md"
    assert main(["replay", "reflect", str(source), "--output", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "反思" in text and "G3" in text and source.name in text

    original = _WORKSTATION.parent / "icl_package"
    workspace = tmp_path / "icl-workspace"
    record = tmp_path / "workspace.json"
    assert (
        main(
            ["icl", "materialize", str(original), str(workspace), "--workspace-record", str(record)]
        )
        == 0
    )
    (workspace / "reflection.md").write_text(text, encoding="utf-8")
    destination = tmp_path / "icl-next"
    assert (
        main(
            [
                "icl",
                "snapshot",
                "--workspace-record",
                str(record),
                str(destination),
                "--package-id",
                "tabletop-reviewed",
            ]
        )
        == 0
    )
    version = verify_package(destination)
    assert "reflection.md" in version.files
    assert (
        version.metadata["icl"]["parent_manifest_sha256"]
        == verify_package(original).manifest_sha256
    )
