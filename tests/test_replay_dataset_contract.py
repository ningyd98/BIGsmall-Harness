from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from bigsmall_harness.app.events import EventBus


def _write_frame(session: Path, name: str, red: int) -> None:
    path = session / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 3), (red, 0, 0)).save(path)


def _observe(
    bus: EventBus, obs_id: str, time: float, x: float, frame: str, *, gripper_open: bool = True
) -> None:
    bus.publish(
        "observation",
        {
            "observation_id": obs_id,
            "sim_time_s": time,
            "world_state": {
                "proprio": {"tcp_pose": [x, 0, 0, 0, 0, 0], "gripper_open": gripper_open}
            },
            "cameras": [
                {"camera_id": "overhead", "frame_path": frame, "width": 2, "height": 3},
                {"camera_id": "wrist", "frame_path": "frames/wrist.png", "width": 2, "height": 3},
            ],
        },
        mission_id="move",
    )


def _rollout(
    root: Path, *, escaped: bool = False, corrected: bool = False, compound_motion: bool = False
) -> Path:
    bus = EventBus(root)
    bus.publish("app_started", {"app": {"stage": "simulation", "driver": {"name": "fake_arm"}}})
    bus.publish(
        "mission_status", {"instruction": "移动物体", "status": "RUNNING"}, mission_id="move"
    )
    for name, red in (("old", 10), ("live", 20), ("after", 30), ("wrist", 40)):
        _write_frame(bus.session_dir, f"frames/{name}.png", red)
    if escaped:
        _write_frame(root, "outside.png", 60)
        (bus.session_dir / "frames/link.png").symlink_to(root / "outside.png")
    _observe(bus, "old", 0, 0.1, "frames/old.png")
    bus.publish(
        "action_blocked",
        {"middleware": "consistency_gate", "code": "context_mismatch"},
        mission_id="move",
    )
    _observe(bus, "live", 1, 0.2, "frames/link.png" if escaped else "frames/live.png")
    action = {
        "action_id": "a",
        "kind": "eef_pose",
        "target_pose": [0.3, 0, 0],
        "source_observation_id": "old",
    }
    if corrected:
        bus.publish("hitl_requested", {"request_id": "r", "action": action}, mission_id="move")
        bus.publish(
            "hitl_resolved",
            {
                "request_id": "r",
                "decision": "modify",
                "modified_action": {"target_pose": [0.4, 0, 0]},
            },
            mission_id="move",
        )
        action = {**action, "target_pose": [0.4, 0, 0]}
    bus.publish("action_dispatch", {"action": action, "sim_time_s": 1}, mission_id="move")
    _observe(bus, "after", 2, 0.5, "frames/after.png")
    bus.publish(
        "action_feedback",
        {
            "accepted": True,
            "physics_steps": 500,
            "sim_time_s": 2,
            "details": {"compound_motion": compound_motion},
        },
        mission_id="move",
    )
    bus.publish(
        "mission_status",
        {"instruction": "移动物体", "status": "FAILED" if corrected else "SUCCEEDED"},
        mission_id="move",
    )
    return bus.session_dir


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_export_aligns_live_state_and_views_to_executed_dispatch(tmp_path: Path) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    session = _rollout(tmp_path / "sessions")
    out = export([session], tmp_path / "out", format="jsonl")
    assert _read_jsonl(out / "meta/tasks.jsonl") == [{"task_index": 0, "task": "移动物体"}]
    (row,) = _read_jsonl(out / "data/chunk-000/episode_000000.jsonl")
    assert row["observation.state"][:3] == [0.2, 0, 0]
    assert row["action"][:3] == [0.3, 0, 0]
    for camera, red in (("overhead", 20), ("wrist", 40)):
        with Image.open(out / row[f"observation.images.{camera}"]["path"]) as frame:
            assert frame.getpixel((0, 0)) == (red, 0, 0)
    (trace,) = _read_jsonl(out / "meta/provenance.jsonl")
    assert trace["source_observation_id"] == "old"
    assert trace["observation_id"] == "live"
    assert (trace["dispatch_sequence"], trace["feedback_sequence"]) == (6, 8)


def test_export_uses_executed_correction_of_failed_mission(tmp_path: Path) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    session = _rollout(tmp_path / "sessions", corrected=True)
    out = export([session], tmp_path / "out", format="jsonl")
    (row,) = _read_jsonl(out / "data/chunk-000/episode_000000.jsonl")
    assert row["action"][:3] == [0.4, 0, 0]
    (episode,) = _read_jsonl(out / "meta/episodes.jsonl")
    assert episode["length"] == 1
    (trace,) = _read_jsonl(out / "meta/provenance.jsonl")
    assert trace["hitl_request_id"] == "r"


def test_export_does_not_label_compound_motion_as_single_dispatched_pose(tmp_path: Path) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    session = _rollout(tmp_path / "sessions", compound_motion=True)
    with pytest.raises(ValueError, match="没有可导出的已执行动作"):
        export([session], tmp_path / "out", format="jsonl")


def test_export_rejects_frame_symlink_escape_without_partial_dataset(tmp_path: Path) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    session = _rollout(tmp_path / "sessions", escaped=True)
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="frame|图像|帧"):
        export([session], destination, format="jsonl")
    assert not destination.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions"]


def test_parquet_embeds_actual_frames_with_lerobot_feature_types(tmp_path: Path) -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    session = _rollout(tmp_path / "sessions")
    out = export([session], tmp_path / "out", format="parquet")
    table = parquet.read_table(out / "data/chunk-000/episode_000000.parquet")
    schema = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    assert schema["observation.images.wrist"]["_type"] == "Image"
    frame = table["observation.images.wrist"][0].as_py()
    assert frame["bytes"] == (session / "frames/wrist.png").read_bytes()
    (stats,) = _read_jsonl(out / "meta/episodes_stats.jsonl")
    assert stats["stats"]["observation.images.wrist"]["count"] == [1]


def test_reflection_groups_four_failure_signals_and_links_evidence(tmp_path: Path) -> None:
    reflect = importlib.import_module("bigsmall_harness.replay.reflection").write_reflection
    bus = EventBus(tmp_path / "sessions")
    events = [
        ("g3_sample", {"accepted": False, "reasons": ["context_mismatch"]}),
        ("action_blocked", {"middleware": "consistency_gate", "code": "context_mismatch"}),
        ("g4_recovery", {"mode": "ESCALATE_CLOUD", "failed_step_id": "grasp"}),
        ("safety_blocked", {"middleware": "safety_shield", "code": "WORKSPACE_LIMIT"}),
        (
            "mission_status",
            {
                "status": "FAILED",
                "instruction": "移动物体",
                "steps": [
                    {
                        "skill_name": "grasp",
                        "status": "FAILED",
                        "metadata": {"reason": "SKILL_TIMEOUT"},
                    },
                ],
            },
        ),
    ]
    for event, payload in events:
        bus.publish(event, payload, mission_id="move")
    result = reflect([bus.session_dir], tmp_path / "reflection.md").read_text(encoding="utf-8")
    assert all(label in result for label in ("G3 拦截", "G4 超限", "Safety 违例", "技能失败"))
    assert all(
        code in result
        for code in (
            "context_mismatch",
            "ESCALATE_CLOUD",
            "WORKSPACE_LIMIT",
            "SKILL_TIMEOUT",
        )
    )
    assert bus.session_id in result and "move" in result
    assert result.count("context_mismatch") == 1


@pytest.mark.parametrize(
    ("action_kind", "skill", "gripper_open", "expected_gripper"),
    [("eef_pose", "PLACE", False, -1.0), ("skill", "GRASP", True, 1.0)],
)
def test_export_keeps_fake_arm_pose_and_gripper_commands(
    tmp_path: Path, action_kind: str, skill: str, gripper_open: bool, expected_gripper: float
) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    bus = EventBus(tmp_path / "sessions")
    bus.publish("app_started", {"app": {"stage": "simulation", "driver": {"name": "fake_arm"}}})
    for name in ("live", "wrist"):
        _write_frame(bus.session_dir, f"frames/{name}.png", 20)
    _observe(bus, "before", 0, 0.2, "frames/live.png", gripper_open=gripper_open)
    action = {
        "action_id": "move-gripper",
        "kind": action_kind,
        "skill_name": skill,
        "target_pose": [0.3, 0, 0],
        "source_observation_id": "before",
    }
    bus.publish("action_dispatch", {"action": action, "sim_time_s": 0}, mission_id="move")
    bus.publish(
        "action_feedback",
        {"accepted": True, "physics_steps": 500, "sim_time_s": 1},
        mission_id="move",
    )
    bus.publish(
        "mission_status", {"instruction": "移动物体", "status": "SUCCEEDED"}, mission_id="move"
    )

    out = export([bus.session_dir], tmp_path / "out", format="jsonl")
    (row,) = _read_jsonl(out / "data/chunk-000/episode_000000.jsonl")
    assert row["action"] == [0.3, 0, 0, expected_gripper]


@pytest.mark.parametrize(
    ("step_id", "skill_step_id", "command_seq"),
    [("grasp:0", None, 0), ("step-0", "grasp", 1), ("step-0", None, 1)],
)
def test_failed_effect_verification_excludes_the_executed_attempt(
    tmp_path: Path, step_id: str, skill_step_id: str | None, command_seq: int
) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    bus = EventBus(tmp_path / "sessions")
    for name in ("live", "wrist"):
        _write_frame(bus.session_dir, f"frames/{name}.png", 20)
    for i, target in enumerate((0.3, 0.4)):
        obs_id = f"before-{i}"
        _observe(bus, obs_id, float(i), 0.2, "frames/live.png")
        action = {
            "action_id": f"a-{i}",
            "kind": "eef_pose",
            "target_pose": [target, 0, 0],
            "source_observation_id": obs_id,
            "step_id": step_id,
            "command_seq": command_seq,
        }
        dispatch = {"action": action, "sim_time_s": i}
        if skill_step_id is not None:
            dispatch["skill_step_id"] = skill_step_id
        bus.publish("action_dispatch", dispatch, mission_id="move")
        bus.publish(
            "action_feedback",
            {"accepted": True, "physics_steps": 500, "sim_time_s": i + 1},
            mission_id="move",
        )
        if i == 0:
            bus.publish(
                "g4_recovery",
                {"mode": "LOCAL_BOUNDED", "failed_step_id": "grasp"},
                mission_id="move",
            )
    bus.publish(
        "mission_status", {"instruction": "移动物体", "status": "SUCCEEDED"}, mission_id="move"
    )

    out = export([bus.session_dir], tmp_path / "out", format="jsonl")
    (row,) = _read_jsonl(out / "data/chunk-000/episode_000000.jsonl")
    assert row["action"][:3] == [0.4, 0, 0]


def test_export_and_reflection_preserve_the_source_session(tmp_path: Path) -> None:
    export = importlib.import_module("bigsmall_harness.replay.lerobot_export").export_lerobot
    reflect = importlib.import_module("bigsmall_harness.replay.reflection").write_reflection
    session = _rollout(tmp_path / "sessions")
    source = session / "events.jsonl"
    original = source.read_bytes()
    destination = session / "exports" / "request"
    with pytest.raises(ValueError, match="会话"):
        export([session], destination / "dataset", format="jsonl")
    with pytest.raises(ValueError, match="会话"):
        reflect([session], source)
    assert source.read_bytes() == original
    assert not destination.exists()
