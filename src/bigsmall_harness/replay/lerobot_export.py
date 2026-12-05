"""将已执行的会话动作导出为 LeRobot v2.1 Parquet 或同结构 JSONL。"""

from __future__ import annotations

import importlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
from PIL import Image

from bigsmall_harness.app.events import StudioEvent, read_session_events

type Record = dict[str, Any]
type ExportFormat = Literal["auto", "jsonl", "parquet"]
type Features = dict[str, Record]

_CHUNK_SIZE = 1000
_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}"
_IMAGE_PATH = "images/{image_key}/episode_{episode_index:06d}/frame_{frame_index:06d}.png"
_POSITION_NAMES = ["tcp_x_m", "tcp_y_m", "tcp_z_m"]
_CAMERA_ID = re.compile(r"[A-Za-z0-9_-]+")
_GRIPPER_SKILLS = {"GRASP": 1.0, "RELEASE": -1.0}
_FAKE_GRIPPER_SKILLS = {**_GRIPPER_SKILLS, "PLACE": -1.0}
_LIBERO_GRIPPER_SKILLS = {**_GRIPPER_SKILLS, "CLOSE_GRIPPER": 1.0, "OPEN_GRIPPER": -1.0}
_FORMAT_GUIDE = """# LeRobot v2.1 数据集

每行代表一个确认执行的动作，以实际下发前的在线观测作为训练输入。动作向量为
末端绝对 XYZ（米）与夹爪指令（-1 打开，1 闭合）。夹爪指令按来源驱动的执行语义解码。
未要求移动夹爪时，使用下发前的夹爪状态。真实采样时间、原始命令、技能步骤和决策参考
观测见 `meta/provenance.jsonl`。无法表示为单步动作的复合运动会跳过。
`timestamp` 按每个动作一帧的名义时间轴生成，不代表物理控制频率。

如需训练，安装 PyArrow 后对相同会话重新执行 `replay export-lerobot --format parquet`，
由 LeRobot v2.1 读取器加载目录，或使用 LeRobot 的 v2.1 至 v3 迁移脚本。
如只保留了 JSONL，可在 LeRobot v2.1 环境运行以下转换。将输入路径改为此数据集根目录，
并为 Parquet 指定一个尚未创建的输出目录。

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES

source, output = Path("dataset-jsonl"), Path("dataset-parquet")

def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)

info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
features = {key: spec for key, spec in info["features"].items() if key not in DEFAULT_FEATURES}
for spec in features.values():
    spec["shape"] = tuple(spec["shape"])
tasks = {row["task_index"]: row["task"] for row in rows(source / "meta/tasks.jsonl")}
dataset = LeRobotDataset.create(
    "local/bigsmall-export", info["fps"], features,
    root=output, robot_type=info["robot_type"], use_videos=False,
)
for episode in sorted((source / "data").glob("chunk-*/episode_*.jsonl")):
    for row in rows(episode):
        frame = {}
        for key, spec in features.items():
            if spec["dtype"] == "image":
                with Image.open(source / row[key]["path"]) as image:
                    frame[key] = np.array(image.convert("RGB"))
            else:
                frame[key] = np.asarray(row[key], dtype=spec["dtype"])
        dataset.add_frame(frame, task=tasks[row["task_index"]])
    dataset.save_episode()
```

[LeRobot 数据集迁移指南](https://huggingface.co/docs/lerobot/main/en/porting_datasets_v3)
"""


@dataclass(frozen=True)
class _Dispatch:
    event: StudioEvent
    observation: StudioEvent | None
    source: StudioEvent | None
    correction: StudioEvent | None


@dataclass(frozen=True)
class _Sample:
    state: list[float]
    action: list[float]
    observation: StudioEvent
    skill_step_id: str | None
    trace: Record


@dataclass
class _Episode:
    session: Path
    mission: StudioEvent
    robot_type: str
    samples: list[_Sample]


def _mapping(value: object) -> Record:
    return value if isinstance(value, dict) else {}


def _number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and abs(value) <= np.finfo(np.float32).max:
            return float(value)
    return None


def _xyz(value: object) -> list[float] | None:
    if not isinstance(value, list | tuple) or len(value) < 3:
        return None
    xyz = [_number(n) for n in value[:3]]
    return [n for n in xyz if n is not None] if None not in xyz else None


def _vectors(
    action: Record, observation: StudioEvent, robot_type: str
) -> tuple[list[float], list[float]] | None:
    world = _mapping(observation.payload.get("world_state"))
    proprio = _mapping(world.get("proprio"))
    position = _xyz(proprio.get("tcp_pose"))
    gripper_open = proprio.get("gripper_open")
    if position is None or not isinstance(gripper_open, bool):
        return None
    current_gripper = -1.0 if gripper_open else 1.0
    gripper = _number(_mapping(action.get("params")).get("gripper"))
    kind = action.get("kind")
    if kind not in ("eef_pose", "directional_delta", "skill"):
        return None
    skill = str(action.get("skill_name") or kind).upper()
    target = _xyz(action.get("target_pose"))
    delta = _xyz(action.get("delta_pose"))
    relative_target = (
        None if delta is None else _xyz([a + b for a, b in zip(position, delta, strict=True)])
    )
    if robot_type in ("fake_arm", "fake_manipulation"):
        gripper = _FAKE_GRIPPER_SKILLS.get(skill)
        target = target or relative_target or (position if gripper is not None else None)
    elif robot_type in ("bigsmall_franka", "mujoco_franka", "bigsmall_mujoco"):
        gripper = _GRIPPER_SKILLS.get(skill)
        if gripper is not None:
            target = position
        elif skill not in ("EEF_POSE", "MOVE_ABOVE", "APPROACH", "LIFT", "PLACE"):
            return None
    elif kind == "skill":
        if robot_type == "libero":
            gripper = _LIBERO_GRIPPER_SKILLS.get(skill)
        elif target is not None or delta is not None or skill not in _GRIPPER_SKILLS:
            return None
        target = position if gripper is not None else None
    elif kind == "directional_delta":
        target = relative_target
    if target is None:
        return None
    return [*position, current_gripper], [
        *target,
        gripper if gripper is not None else current_gripper,
    ]


def _actually_executed(payload: Record) -> bool:
    details = _mapping(payload.get("details"))
    return (
        payload.get("accepted") is True
        and not payload.get("error_code")
        and payload.get("safety_violation") is not True
        and not details.get("shadow_only")
        and not details.get("dry_run")
        and (
            (_number(payload.get("physics_steps")) or 0) > 0
            or details.get("sent_to_hardware") is True
        )
        and all(
            _mapping(decision).get("outcome") == "ALLOW"
            for decision in payload.get("middleware", [])
        )
    )


def _step_id(dispatch: _Dispatch, action: Record) -> str | None:
    skill_step_id = dispatch.event.payload.get("skill_step_id")
    if isinstance(skill_step_id, str) and skill_step_id:
        return skill_step_id
    if (_number(action.get("command_seq")) or 0) > 0:
        # Older fast-loop logs carry the policy's step ID instead of the skill's.
        return None
    return str(action.get("step_id") or "").rsplit(":", 1)[0]


def _sample(dispatch: _Dispatch, feedback: StudioEvent, robot_type: str) -> _Sample | None:
    observation = dispatch.observation
    source = dispatch.source
    action = _mapping(dispatch.event.payload.get("action"))
    dispatched_at = _number(dispatch.event.payload.get("sim_time_s"))
    observed_at = _number(observation.payload.get("sim_time_s")) if observation else None
    feedback_at = _number(feedback.payload.get("sim_time_s"))
    if (
        observation is None
        or source is None
        or dispatched_at is None
        or observed_at is None
        or feedback_at is None
        or not math.isclose(observed_at, dispatched_at, rel_tol=0, abs_tol=1e-6)
        or feedback_at < dispatched_at - 1e-6
        or not _actually_executed(feedback.payload)
        or _mapping(feedback.payload.get("details")).get("compound_motion") is True
        or (
            "action_id" in feedback.payload
            and feedback.payload["action_id"] != action.get("action_id")
        )
    ):
        return None
    vectors = _vectors(action, observation, robot_type)
    if vectors is None:
        return None
    state, target = vectors
    correction = dispatch.correction
    skill_step_id = _step_id(dispatch, action)
    trace = {
        "session_id": dispatch.event.session_id,
        "mission_id": dispatch.event.mission_id,
        "action": action,
        "skill_step_id": skill_step_id,
        "source_observation_id": source.payload["observation_id"],
        "source_observation_sequence": source.sequence,
        "source_observation_time_s": source.payload.get("sim_time_s"),
        "observation_id": observation.payload["observation_id"],
        "observation_sequence": observation.sequence,
        "dispatch_sequence": dispatch.event.sequence,
        "feedback_sequence": feedback.sequence,
        "observation_time_s": observed_at,
        "dispatch_time_s": dispatched_at,
        "feedback_time_s": feedback_at,
        "hitl_request_id": correction.payload["request_id"] if correction else None,
        "hitl_resolution_sequence": correction.sequence if correction else None,
    }
    return _Sample(state, target, observation, skill_step_id, trace)


def _modified_as_dispatched(resolved: StudioEvent, requested: Record, actual: Record) -> bool:
    patch = _mapping(resolved.payload.get("modified_action"))
    control_fields = ("kind", "skill_name", "target_pose", "delta_pose", "params")
    return any(key in patch and requested.get(key) != patch[key] for key in control_fields) and all(
        actual.get(key) == patch[key] for key in control_fields if key in patch
    )


def _event_path(session: Path) -> Path:
    path = session / "events.jsonl"
    if path.is_symlink():
        raise ValueError(f"会话事件文件必须位于会话目录：{path}")
    return path


def _read_episodes(session: Path) -> list[_Episode]:
    events = read_session_events(_event_path(session))
    if not events:
        return []
    if any(e.session_id != events[0].session_id for e in events) or any(
        left.sequence >= right.sequence for left, right in zip(events, events[1:], strict=False)
    ):
        raise ValueError(f"会话日志中的来源或事件顺序不一致：{session}")
    observations: dict[str, StudioEvent] = {}
    latest: StudioEvent | None = None
    pending: dict[str, _Dispatch | None] = {}
    requests: dict[tuple[str, str], Record] = {}
    corrections: dict[tuple[str, str], tuple[StudioEvent, Record]] = {}
    missions: dict[str, StudioEvent] = {}
    samples: dict[str, list[_Sample | None]] = {}
    unverified: dict[tuple[str, str | None], list[int]] = {}
    verified: dict[tuple[str, str], str] = {}
    robot_type = "bigsmall_harness"
    for event in events:
        payload = event.payload
        mission_id = event.mission_id
        if event.type == "app_started":
            app = _mapping(payload.get("app"))
            if app.get("stage") in ("shadow", "dry_run"):
                return []
            robot_type = str(_mapping(app.get("driver")).get("name") or robot_type)
        if event.type == "observation" and isinstance(payload.get("observation_id"), str):
            latest = event
            observations[payload["observation_id"]] = event
        if mission_id is None:
            continue
        if event.type == "mission_status":
            missions[mission_id] = event
        elif event.type == "hitl_requested" and isinstance(payload.get("request_id"), str):
            requests[mission_id, payload["request_id"]] = _mapping(payload.get("action"))
        elif event.type == "hitl_resolved" and isinstance(payload.get("request_id"), str):
            original = requests.pop((mission_id, payload["request_id"]), {})
            action_id = original.get("action_id")
            if payload.get("decision") == "modify" and isinstance(action_id, str):
                corrections[mission_id, action_id] = (event, original)
        elif event.type == "action_dispatch":
            action = _mapping(payload.get("action"))
            action_id = action.get("action_id")
            correction = (
                corrections.pop((mission_id, action_id), None)
                if isinstance(action_id, str)
                else None
            )
            confirmed = (
                correction[0]
                if correction and _modified_as_dispatched(*correction, action)
                else None
            )
            if mission_id in pending:
                # Legacy feedback does not carry IDs. An ambiguous pair cannot label a sample.
                pending[mission_id] = None
                continue
            source_id = action.get("source_observation_id")
            source = observations.get(source_id) if isinstance(source_id, str) else None
            pending[mission_id] = _Dispatch(event, latest, source, confirmed)
        elif event.type == "action_feedback":
            dispatch = pending.pop(mission_id, None)
            if dispatch is not None:
                sample = _sample(dispatch, event, robot_type)
                if sample is not None or _actually_executed(payload):
                    rows = samples.setdefault(mission_id, [])
                    if sample is not None:
                        key = (mission_id, sample.skill_step_id)
                        unverified.setdefault(key, []).append(len(rows))
                    rows.append(sample)
        elif event.type == "g4_recovery" and isinstance(payload.get("failed_step_id"), str):
            for failed in (payload["failed_step_id"], None):
                for index in unverified.pop((mission_id, failed), []):
                    samples[mission_id][index] = None
        elif event.type == "g4_ledger":
            for step_id, commit in _mapping(payload.get("committed_steps")).items():
                evidence = _mapping(commit).get("evidence_hash")
                key = (mission_id, step_id)
                if isinstance(evidence, str) and evidence != verified.get(key):
                    verified[key] = evidence
                    unverified.pop(key, None)
                    unverified.pop((mission_id, None), None)
    episodes = []
    for mission_id, mission in missions.items():
        selection: list[_Sample] = []
        status = mission.payload.get("status")
        failed_steps = {
            _mapping(step.get("metadata")).get("step_id")
            for step in mission.payload.get("steps", [])
            if isinstance(step, dict) and step.get("status") != "SUCCEEDED"
        }
        unresolved_legacy = set(unverified.get((mission_id, None), ()))
        for index, sample in enumerate([*samples.get(mission_id, []), None]):
            if (
                sample is not None
                and sample.skill_step_id not in failed_steps
                and sample.trace["feedback_sequence"] < mission.sequence
                and (
                    status == "SUCCEEDED"
                    or (
                        status == "FAILED"
                        and sample.trace["hitl_request_id"] is not None
                        and index not in unresolved_legacy
                    )
                )
            ):
                selection.append(sample)
            elif selection:
                episodes.append(_Episode(session, mission, robot_type, selection))
                selection = []
    return episodes


def _json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _write_jsonl(path: Path, rows: Iterable[Record]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(_json_line(row) + "\n")


def _image_frames(root: Path, observation: StudioEvent) -> dict[str, Path]:
    frames: dict[str, Path] = {}
    for item in observation.payload.get("cameras", []):
        camera = _mapping(item)
        camera_id, relative = camera.get("camera_id"), camera.get("frame_path")
        if not isinstance(camera_id, str) or _CAMERA_ID.fullmatch(camera_id) is None:
            raise ValueError(f"无效的图像相机标识：{camera_id!r}")
        key = f"observation.images.{camera_id}"
        if key in frames or not isinstance(relative, str):
            raise ValueError(f"重复的相机或无效的图像帧：{camera_id}")
        path = (root / relative).resolve()
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not path.is_relative_to(root / "frames")
            or not path.is_file()
        ):
            raise ValueError(f"图像帧必须指向会话 frames 目录内存在的文件：{relative}")
        frames[key] = path
    return frames


def _numeric_features() -> Features:
    features: Features = {
        "observation.state": {
            "dtype": "float32",
            "shape": [4],
            "names": [*_POSITION_NAMES, "gripper_state"],
        },
        "action": {
            "dtype": "float32",
            "shape": [4],
            "names": [*_POSITION_NAMES, "gripper_command"],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    }
    for key in ("frame_index", "episode_index", "index", "task_index"):
        features[key] = {"dtype": "int64", "shape": [1], "names": None}
    return features


@dataclass
class _ImageStats:
    sums: np.ndarray
    squares: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    pixels: int = 0
    count: int = 0

    @classmethod
    def empty(cls) -> _ImageStats:
        return cls(np.zeros(3), np.zeros(3), np.ones(3), np.zeros(3))

    def add(self, rgb: Image.Image) -> None:
        values = np.asarray(rgb, dtype=np.float64).reshape(-1, 3) / 255
        self.sums += values.sum(axis=0)
        self.squares += np.square(values).sum(axis=0)
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))
        self.pixels += len(values)
        self.count += 1

    def finish(self) -> Record:
        mean = self.sums / self.pixels
        std = np.sqrt(np.maximum(self.squares / self.pixels - np.square(mean), 0))
        stats = {"min": self.minimum, "max": self.maximum, "mean": mean, "std": std}
        result = {key: vector.reshape(3, 1, 1).tolist() for key, vector in stats.items()}
        return {**result, "count": [self.count]}


def _arrow_schema(arrow: Any, features: Features) -> Any:
    arrow_fields = {}
    hf_fields: Record = {}
    for key, feature in features.items():
        dtype = feature["dtype"]
        size = feature["shape"][0]
        if dtype == "image":
            arrow_fields[key] = arrow.struct([("bytes", arrow.binary()), ("path", arrow.string())])
            hf_fields[key] = {"_type": "Image"}
        else:
            scalar = arrow.float32() if dtype == "float32" else arrow.int64()
            hf_field = {"dtype": dtype, "_type": "Value"}
            arrow_fields[key] = scalar if size == 1 else arrow.list_(scalar, list_size=size)
            hf_fields[key] = (
                hf_field
                if size == 1
                else {
                    "feature": hf_field,
                    "length": size,
                    "_type": "Sequence",
                }
            )
    metadata = {b"huggingface": _json_line({"info": {"features": hf_fields}}).encode()}
    return arrow.schema(list(arrow_fields.items()), metadata=metadata)


def _write_dataset(
    root: Path, episodes: list[_Episode], arrow: Any, parquet: Any, storage: str
) -> None:
    meta = root / "meta"
    meta.mkdir()
    features = _numeric_features()
    tasks: dict[str, int] = {}
    episode_meta: list[Record] = []
    provenance: list[Record] = []
    statistics: list[Record] = []
    global_index = 0
    cameras: set[str] | None = None
    for episode_index, episode in enumerate(episodes):
        task = episode.mission.payload["instruction"]
        task_index = tasks.setdefault(task, len(tasks))
        rows: list[Record] = []
        image_stats: dict[str, _ImageStats] = {}
        for frame_index, sample in enumerate(episode.samples):
            index = global_index + frame_index
            row: Record = {
                "observation.state": sample.state,
                "action": sample.action,
                "timestamp": float(frame_index),
                "frame_index": frame_index,
                "episode_index": episode_index,
                "index": index,
                "task_index": task_index,
            }
            sources = _image_frames(episode.session, sample.observation)
            if cameras is None:
                cameras = set(sources)
            if sources.keys() != cameras:
                raise ValueError("相机视角不一致，请按相同传感器配置分别导出会话")
            for key, source in sources.items():
                relative = _IMAGE_PATH.format(
                    image_key=key, episode_index=episode_index, frame_index=frame_index
                )
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(source) as image:
                    shape = [image.height, image.width, 3]
                    feature = features.setdefault(
                        key,
                        {
                            "dtype": "image",
                            "shape": shape,
                            "names": ["height", "width", "channels"],
                        },
                    )
                    if shape != feature["shape"]:
                        raise ValueError(f"相机图像尺寸不一致：{key}")
                    rgb = image.convert("RGB")
                    if image.mode == "RGB" and image.format == "PNG":
                        target.write_bytes(source.read_bytes())
                    else:
                        rgb.save(target)
                    image_stats.setdefault(key, _ImageStats.empty()).add(rgb)
                row[key] = {"path": relative}
                if parquet is not None:
                    row[key]["bytes"] = target.read_bytes()
            rows.append(row)
            provenance.append(
                {
                    "index": index,
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    **sample.trace,
                }
            )
        stem = _DATA_PATH.format(
            episode_chunk=episode_index // _CHUNK_SIZE, episode_index=episode_index
        )
        path = root / f"{stem}.{storage}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if parquet is None:
            _write_jsonl(path, rows)
        else:
            parquet.write_table(
                arrow.Table.from_pylist(rows, schema=_arrow_schema(arrow, features)), path
            )
        stats: Record = {key: collector.finish() for key, collector in image_stats.items()}
        for key in _numeric_features():
            dtype = features[key]["dtype"]
            array = np.asarray([row[key] for row in rows], dtype=dtype)
            stats[key] = {
                "min": np.atleast_1d(array.min(axis=0)).tolist(),
                "max": np.atleast_1d(array.max(axis=0)).tolist(),
                "mean": np.atleast_1d(array.mean(axis=0)).tolist(),
                "std": np.atleast_1d(array.std(axis=0)).tolist(),
                "count": [len(rows)],
            }
        statistics.append({"episode_index": episode_index, "stats": stats})
        episode_meta.append({"episode_index": episode_index, "tasks": [task], "length": len(rows)})
        global_index += len(rows)
    (meta / "info.json").write_text(
        _json_line(
            {
                "codebase_version": "v2.1",
                "robot_type": episodes[0].robot_type,
                "total_episodes": len(episodes),
                "total_frames": global_index,
                "total_tasks": len(tasks),
                "total_videos": 0,
                "total_chunks": (len(episodes) + _CHUNK_SIZE - 1) // _CHUNK_SIZE,
                "chunks_size": _CHUNK_SIZE,
                "fps": 1,
                "splits": {"train": f"0:{len(episodes)}"},
                "data_path": f"{_DATA_PATH}.{storage}",
                "video_path": None,
                "image_path": _IMAGE_PATH,
                "features": features,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_jsonl(
        meta / "tasks.jsonl", ({"task_index": n, "task": task} for task, n in tasks.items())
    )
    _write_jsonl(meta / "episodes.jsonl", episode_meta)
    _write_jsonl(meta / "episodes_stats.jsonl", statistics)
    _write_jsonl(meta / "provenance.jsonl", provenance)
    (root / "README.md").write_text(_FORMAT_GUIDE, encoding="utf-8")


def export_lerobot(
    session_dirs: Sequence[Path], destination: Path, *, format: ExportFormat = "auto"
) -> Path:
    """导出完成后原子发布目录，已有非空目录保留原样。"""
    if format not in ("auto", "jsonl", "parquet"):
        raise ValueError(f"不支持的 LeRobot 导出格式：{format}")
    arrow = parquet = None
    if format != "jsonl":
        try:
            arrow = importlib.import_module("pyarrow")
            parquet = importlib.import_module("pyarrow.parquet")
        except ModuleNotFoundError as exc:
            if exc.name not in ("pyarrow", "pyarrow.parquet"):
                raise
            if format == "parquet":
                raise ValueError("导出 Parquet 需要安装 pyarrow") from exc
    storage = "parquet" if parquet is not None else "jsonl"
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(f"数据集目标必须是新建路径或空目录：{destination}")
    sessions = tuple(dict.fromkeys(path.resolve(strict=True) for path in session_dirs))
    if any(destination.resolve().is_relative_to(session) for session in sessions):
        raise ValueError("数据集目标不能位于源会话目录内")
    episodes = [
        episode
        for session in sessions
        for episode in _read_episodes(session)
        if isinstance(episode.mission.payload.get("instruction"), str)
        and episode.mission.payload["instruction"].strip()
    ]
    if not episodes:
        raise ValueError("会话没有可导出的已执行动作；需要成功任务或已执行的人工修改")
    if len({episode.robot_type for episode in episodes}) != 1:
        raise ValueError("机器人驱动类型不一致，请分别导出会话")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lerobot-", dir=destination.parent) as staging:
        root = Path(staging) / "dataset"
        root.mkdir()
        _write_dataset(root, episodes, arrow, parquet, storage)
        root.rename(destination)
    return destination
