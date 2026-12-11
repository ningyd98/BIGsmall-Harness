"""从应用会话导出可离线查看的时间轴。"""

from __future__ import annotations

import base64
import html
import json
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bigsmall_harness.app.events import read_session_events
from bigsmall_harness.schemas import ObservationPayload

_RERUN_LOCK = threading.Lock()


def export_session_html(events_path: Path, output: Path) -> Path:
    events = read_session_events(events_path)
    rows = []
    for event in events:
        data = html.escape(json.dumps(event.payload, ensure_ascii=False, indent=2))
        rows.append(
            f"<tr><td>{event.sequence}</td><td>{html.escape(event.timestamp_utc.isoformat())}</td>"
            f"<td>{html.escape(event.type)}</td><td><pre>{data}</pre></td></tr>"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>BIGsmall 会话回放</title>'
        "<style>body{font:15px system-ui;margin:2rem;color:#172333}table{border-collapse:collapse}"
        "th,td{padding:.6rem;border:1px solid #d0d7df;text-align:left;vertical-align:top}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>BIGsmall 会话回放</h1>"
        "<table><thead><tr><th>顺序</th><th>发生时间（UTC）</th><th>事件</th><th>详情</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></html>",
        encoding="utf-8",
    )
    return output


def export_session_rerun(events_path: Path, output: Path) -> Path:
    import rerun as rr

    events = read_session_events(events_path)
    session = events[0].session_id if events else "empty"
    output.parent.mkdir(parents=True, exist_ok=True)
    with _RERUN_LOCK:
        recording = rr.RecordingStream(f"bigsmall-harness-session-{session}")
        recording.save(str(output))
        for event in events:
            recording.set_time("事件序号", sequence=event.sequence)
            recording.set_time("记录时间", timestamp=event.timestamp_utc)
            recording.log("会话/事件", rr.TextLog(event.model_dump_json()))
            for camera in event.payload.get("cameras", []) if event.type == "observation" else []:
                path = (events_path.parent / camera["frame_path"]).resolve()
                if path.is_relative_to(events_path.parent.resolve()) and path.is_file():
                    recording.log(f"相机/{camera['camera_id']}", rr.EncodedImage(path=path))
        recording.flush()
    return output


@dataclass(frozen=True)
class GeneralizedStudioSample:
    observation: ObservationPayload
    event: str
    detail: dict[str, Any]
    metrics: dict[str, float]
    ft_shield: dict[str, Any]


def export_generalized_rerun(samples: Sequence[GeneralizedStudioSample], output: Path) -> Path:
    import rerun as rr

    episode = samples[0].observation.episode_id
    with (
        _RERUN_LOCK,
        rr.RecordingStream("bigsmall-harness-everyday", recording_id=episode) as recording,
    ):
        recording.save(str(output))
        for sequence, sample in enumerate(samples):
            observation = sample.observation
            recording.set_time("simulation", duration=observation.sim_time_s)
            recording.set_time("console_event", sequence=sequence)
            event = {
                "event": sample.event,
                "scene_id": observation.metadata.get("scene_id"),
                "instruction": observation.metadata.get("instruction"),
                "detail": sample.detail,
                "ft_shield": sample.ft_shield,
            }
            recording.log("episode/events", rr.TextLog(json.dumps(event, ensure_ascii=False)))
            for camera in observation.cameras:
                if camera.rgb_png_base64 is not None:
                    recording.log(
                        f"cameras/{camera.camera_id}",
                        rr.EncodedImage(
                            contents=base64.b64decode(camera.rgb_png_base64),
                            media_type="image/png",
                        ),
                    )
            dual = observation.secondary_wrist_wrench_nm is not None
            for arm, wrench in (
                ("left" if dual else "single", observation.wrist_wrench_nm),
                ("right", observation.secondary_wrist_wrench_nm),
            ):
                if wrench is None:
                    continue
                for axis, value in zip(
                    ("Fx_N", "Fy_N", "Fz_N", "Tx_Nm", "Ty_Nm", "Tz_Nm"), wrench, strict=True
                ):
                    recording.log(f"wrist/{arm}/{axis}", rr.Scalars([value]))
                recording.log(f"wrist/{arm}/force_N", rr.Scalars([math.hypot(*wrench[:3])]))
                recording.log(f"wrist/{arm}/torque_Nm", rr.Scalars([math.hypot(*wrench[3:])]))
            for name, value in sample.metrics.items():
                recording.log(f"physics/{name}", rr.Scalars([value]))
            recording.log("safety/ft_shield_blocks", rr.Scalars([sample.ft_shield["blocks"]]))
        recording.flush()
    return output
