"""从应用事件提取可追溯的失败簇并生成 ICL 反思草稿。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from bigsmall_harness.app.events import StudioEvent, read_session_events

_G3 = "G3 拦截"
_G4 = "G4 超限"
_SAFETY = "Safety 违例"
_SKILL = "技能失败"
_CATEGORIES = (_G3, _G4, _SAFETY, _SKILL)
_ACTIONS = {
    _G3: "复核决策源与在线观测的上下文、时效及误差预算，补充重新观察后的复现案例。",
    _G4: "复核依赖子图、局部恢复预算及已提交的不可逆步骤，录入相同前提下的回归用例。",
    _SAFETY: "复核拦截原因、当前安全配置与场景边界，保留拦截证据并在仿真中验证修复。",
    _SKILL: "核对技能输入、前置条件、驱动回执和可观察的后置条件，再验证修复。",
}


@dataclass(frozen=True)
class _Finding:
    category: str
    code: str
    event: StudioEvent
    evidence: str = ""


def _code(payload: dict[str, Any], default: str) -> str:
    reasons = payload.get("reasons")
    return str(
        payload.get("code") or (reasons[0] if isinstance(reasons, list) and reasons else default)
    )


def _signal(event: StudioEvent) -> _Finding | None:
    payload = event.payload
    if event.type == "g3_sample" and payload.get("accepted") is False:
        return _Finding(_G3, _code(payload, "G3_REJECTED"), event)
    if event.type == "safety_blocked" or (
        event.type == "action_blocked" and payload.get("middleware") == "safety_shield"
    ):
        return _Finding(_SAFETY, _code(payload, "SAFETY_BLOCKED"), event)
    if event.type == "action_blocked":
        category = _G3 if payload.get("middleware") == "consistency_gate" else _SKILL
        return _Finding(category, _code(payload, "ACTION_BLOCKED"), event)
    if event.type == "g4_recovery":
        mode = payload.get("mode")
        if mode in ("ESCALATE_CLOUD", "TIME_BUDGET_EXCEEDED", "RETRY_LIMIT_EXCEEDED"):
            return _Finding(_G4, str(mode), event, str(payload.get("failed_step_id") or ""))
        if mode == "SAFE_STOP":
            return _Finding(_SAFETY, str(mode), event, str(payload.get("failed_step_id") or ""))
    if event.type == "action_feedback" and (
        payload.get("safety_violation") is True or payload.get("accepted") is False
    ):
        category = _SAFETY if payload.get("safety_violation") is True else _SKILL
        return _Finding(
            category,
            str(payload.get("error_code") or "DISPATCH_REJECTED"),
            event,
            str(payload.get("message") or ""),
        )
    if event.type == "estop" and payload.get("active") is True:
        return _Finding(_SAFETY, "ESTOP", event, str(payload.get("reason") or ""))
    return None


def _findings(events: Sequence[StudioEvent]) -> list[_Finding]:
    findings: list[_Finding] = []
    seen_codes: dict[str | None, set[str]] = defaultdict(set)
    for event in events:
        if signal := _signal(event):
            # One gate rejection can emit a sample and an adjacent block record.
            if (
                findings
                and signal.category == _G3
                and findings[-1].event.type == "g3_sample"
                and event.type == "action_blocked"
                and signal.code == findings[-1].code
                and event.mission_id == findings[-1].event.mission_id
                and event.sequence == findings[-1].event.sequence + 1
            ):
                measured = findings.pop().event
                bound = measured.payload.get("bound_m")
                bound_text = "未产生有效估计" if bound is None else f"{bound} m"
                signal = _Finding(
                    _G3,
                    signal.code,
                    event,
                    f"量测事件 #{measured.sequence}，估计上界 {bound_text}，"
                    f"容许误差 {measured.payload.get('allowed_m')} m",
                )
            findings.append(signal)
            seen_codes[event.mission_id].add(signal.code)
        if event.type != "mission_status" or event.payload.get("status") not in (
            "FAILED",
            "ESTOPPED",
        ):
            continue
        steps = event.payload.get("steps", ())
        known = seen_codes[event.mission_id]
        reported_step = False
        for step in steps:
            if not isinstance(step, dict) or step.get("status") == "SUCCEEDED":
                continue
            metadata = step.get("metadata") or {}
            reason = str(metadata.get("reason") or step.get("status") or "SKILL_FAILED")
            if reason == "DAG_STOPPED":
                continue
            reported_step = True
            if reason not in known:
                skill = step.get("skill_name") or "未记录技能"
                error = step.get("error_message") or ""
                findings.append(_Finding(_SKILL, reason, event, f"{skill} {error}".strip()))
        if not reported_step and not known:
            category = _SAFETY if event.payload["status"] == "ESTOPPED" else _SKILL
            findings.append(
                _Finding(
                    category,
                    str(event.payload["status"]),
                    event,
                    str(event.payload.get("detail") or ""),
                )
            )
    return findings


def _label(value: object) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    longest = max(map(len, re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    return f"{fence} {text} {fence}"


def write_reflection(session_dirs: Sequence[Path], destination: Path) -> Path:
    """写入中文 Markdown，记录会话、任务和事件序号。"""
    if not session_dirs:
        raise ValueError("至少需要一个会话才能生成反思")
    if destination.is_symlink():
        raise FileExistsError(f"反思目标不能是符号链接：{destination}")
    buckets: dict[str, dict[str, list[_Finding]]] = {
        category: defaultdict(list) for category in _CATEGORIES
    }
    tasks: dict[tuple[str, str | None], str] = {}
    sessions = tuple(dict.fromkeys(path.resolve(strict=True) for path in session_dirs))
    for session in sessions:
        source = session / "events.jsonl"
        if source.is_symlink() or destination.resolve().is_relative_to(session):
            raise ValueError(f"反思需要保留原始会话事件文件：{source}")
        events = read_session_events(source)
        for event in events:
            if event.type == "mission_status" and isinstance(event.payload.get("instruction"), str):
                tasks[(event.session_id, event.mission_id)] = event.payload["instruction"]
        for finding in _findings(events):
            buckets[finding.category][finding.code].append(finding)

    count = sum(len(items) for groups in buckets.values() for items in groups.values())
    lines = [
        "# 会话失败反思草稿",
        "",
        f"共分析 {len(sessions)} 个会话，记录 {count} 条失败事件。"
        "包含最终成功任务途中已观测到的拦截与失败。",
    ]
    for category in _CATEGORIES:
        groups = buckets[category]
        lines.extend(("", f"## {category}", ""))
        if not groups:
            lines.append("未发现该类失败事件。")
            continue
        lines.extend((_ACTIONS[category], ""))
        for code, items in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
            lines.extend((f"### {_label(code)}（{len(items)} 条）", ""))
            for finding in items:
                event = finding.event
                mission = event.mission_id or "无任务标识"
                task = tasks.get((event.session_id, event.mission_id))
                context = f" · 指令 {_label(task)}" if task else ""
                detail = f" · {_label(finding.evidence)}" if finding.evidence else ""
                lines.append(
                    f"- 会话 {_label(event.session_id)} · 任务 {_label(mission)} · "
                    f"事件 #{event.sequence} {_label(event.type)} · "
                    f"{event.timestamp_utc.isoformat()}{context}{detail}"
                )
            lines.append("")
    lines.extend(
        (
            "",
            "## 知识包记录",
            "",
            "人工复核上面的事件后，可在 `icl materialize` 生成的工作区中保存此 Markdown，"
            "再运行 `icl snapshot` 生成新版知识包。",
        )
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reflection-", dir=destination.parent) as staging:
        draft = Path(staging) / "reflection.md"
        draft.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        draft.replace(destination)
    return destination
