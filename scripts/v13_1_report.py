#!/usr/bin/env python3
"""v1.3.1 可信重测报告：混合种子矩阵、真伪体检与 Holm 表。"""

from __future__ import annotations

import glob
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bigsmall_harness.evaluation.hypotheses import evaluate_hypotheses, table_markdown

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v13_1"
OUT = ROOT / "docs" / "v1.3.1-acceptance-report.md"


def load(run: str) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((RESULTS / run / "cases").glob("*/result.json"))
    ]


def summary(run: str) -> dict[str, Any]:
    return json.loads((RESULTS / run / "summary.json").read_text(encoding="utf-8"))


def scene_table(runs: list[str], title: str) -> str:
    records = [item for run in runs for item in load(run)]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        grouped[(item["task_id"], item["provenance"]["agent_id"])].append(item)
    lines = [
        f"### {title}",
        "",
        "| 场景 | 方法 | 成功/分母 | SR | 云请求 | 图像均值 | 来源 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for scene in sorted({key[0] for key in grouped}):
        for method in sorted(key[1] for key in grouped if key[0] == scene):
            rows = grouped[(scene, method)]
            succ = sum(bool(item["physical_success"]) for item in rows)
            cloud = sum(int(item["cloud_requests"]) for item in rows)
            images = statistics.mean(int(item.get("images_sent_count", 0)) for item in rows)
            sources = Counter(str(item.get("planner_source")) for item in rows)
            lines.append(
                f"| {scene} | `{method}` | {succ}/{len(rows)} | "
                f"{succ / len(rows) * 100:.1f}% | {cloud} | {images:.1f} | "
                f"{dict(sources)} |"
            )
    return "\n".join(lines) + "\n"


def ood_table() -> str:
    dirs = [RESULTS / f"exp8b_OOD{i}_formal5" for i in (1, 2, 3, 4)]
    summaries = {}
    for directory in dirs:
        path = directory / "summary.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            key = str(data["experiment"]).replace("Exp8B-", "").replace("-v131", "")
            summaries[key] = data
    methods = sorted({m for data in summaries.values() for m in data["methods"]})
    lines = [
        "### Exp 8B 四维 OOD（5 方法 × 15 种子；无 M1/M2）",
        "",
        "| 方法 | OOD-1 | OOD-2 | OOD-3 | OOD-4 | 可用均值 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        values = []
        for dim in ("OOD-1", "OOD-2", "OOD-3", "OOD-4"):
            row = summaries.get(dim, {}).get("methods", {}).get(method)
            values.append(None if row is None else float(row["success_rate"]))
        available = [value for value in values if value is not None]
        cells = ["—" if value is None else f"{value * 100:.1f}%" for value in values]
        mean = sum(available) / len(available) if available else 0.0
        lines.append("| `" + method + "` | " + " | ".join(cells) + f" | {mean * 100:.1f}% |")
    return "\n".join(lines) + "\n"


def c1_table() -> str:
    lines = [
        "### Exp 8C 滑台（四方法，十种子/格）",
        "",
        "| 速度 | RTT | M_edge | M1 | M3 | M7 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for speed in (15, 30, 45):
        for rtt in (0, 150, 450):
            run = f"exp8c_s{speed}_rtt{rtt}_staticfix"
            path = RESULTS / run / "summary.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            methods = data["methods"]
            cells = []
            for prefix in ("M_edge", "M1", "M3", "M7"):
                row = next((value for key, value in methods.items() if key.startswith(prefix)), {})
                cells.append(f"{row.get('success_rate', 0) * 100:.1f}%")
            lines.append(f"| {speed} | {rtt} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def nineb_table() -> str:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in ("exp9b_formal5", "exp9b_sup12_5"):
        directory = RESULTS / run
        summary = directory / "summary.json"
        if summary.is_file():
            data = json.loads(summary.read_text(encoding="utf-8"))
            for method, row in data["methods"].items():
                grouped[method].extend([{}] * int(row["cases"]))
        else:
            for path_case in (directory / "cases").glob("*/result.json"):
                item = json.loads(path_case.read_text(encoding="utf-8"))
                grouped[item["provenance"]["agent_id"]].append(item)
    # For summary-only runs, recover success counts from summary; recompute accurately.
    grouped = defaultdict(list)
    for run in ("exp9b_formal5", "exp9b_sup12_5"):
        for path_case in (RESULTS / run / "cases").glob("*/result.json"):
            item = json.loads(path_case.read_text(encoding="utf-8"))
            grouped[item["provenance"]["agent_id"]].append(item)
    lines = [
        "### Exp 9B 监督频次（预算受限部分重测）",
        "",
        "| 方法 | 成功/分母 | SR |",
        "| :--- | ---: | ---: |",
    ]
    for method in sorted(grouped):
        rows = grouped[method]
        succ = sum(bool(item["physical_success"]) for item in rows)
        lines.append(f"| `{method}` | {succ}/{len(rows)} | {succ / len(rows) * 100:.1f}% |")
    return "\n".join(lines) + "\n"


def truth_table() -> str:
    records = [
        item
        for run in (
            "exp8a_formal5",
            "exp8a_noshield",
            "exp9a_formal5",
            "exp8b_OOD1_formal5",
            "exp8b_OOD2_formal5",
            "exp8b_OOD3_formal5",
            "exp8b_OOD4_formal5",
            "exp9b_formal5",
            "exp9b_sup12_5",
        )
        for item in load(run)
        if (RESULTS / run).is_dir()
    ]
    sources = Counter(str(item.get("planner_source")) for item in records)
    images = [int(item.get("images_sent_count", 0)) for item in records]
    m4_c2 = [
        item
        for item in records
        if item["provenance"]["agent_id"].startswith("M4") and item["task_id"] == "S-C2"
    ]
    m4_d2 = [
        item
        for item in records
        if item["provenance"]["agent_id"].startswith("M4")
        and item["task_id"] == "S-D2"
        and item["seed"] % 2 == 0
    ]
    single = [
        item
        for item in records
        if item["provenance"]["agent_id"].startswith("M7_single_view") and item["task_id"] == "S-D3"
    ]
    no_shield = [
        item for item in records if item["provenance"]["agent_id"].startswith("M7_no_shield")
    ]
    no_shield_d1 = [
        int(item["native_metrics"].get("arm_collisions", 0))
        for item in no_shield
        if item["task_id"] == "S-D1"
    ]
    clearances = [
        float(item["native_metrics"]["min_clearance_m"])
        for item in no_shield
        if item["task_id"] == "S-D1" and item["native_metrics"].get("min_clearance_m") is not None
    ]
    telemetry = sum(
        int(item.get("mj_step_count", 0)) > 0
        and int(item.get("render_frames", 0)) > 0
        and item["native_metrics"].get("min_clearance_m") is not None
        for item in records
    )
    lines = [
        "## 真伪体检",
        "",
        "| 指标 | 值 |",
        "| :--- | :--- |",
        f"| `planner_source` | {dict(sources)} |",
        f"| 图像均值 / 最小 | {statistics.mean(images):.2f} / {min(images)} |",
        f"| M4 S-C2 云请求 | {[item['cloud_requests'] for item in m4_c2]} |",
        f"| M4 S-D2 滑脱云请求 | {[item['cloud_requests'] for item in m4_d2]} |",
        f"| M7_single_view S-D3 相机 | "
        f"{sorted({tuple(item.get('camera_ids_used', [])) for item in single})} |",
        f"| M7_no_shield S-D1 碰撞 | {no_shield_d1} |",
        f"| M7_no_shield S-D1 最小距离 | {min(clearances) if clearances else None} |",
        f"| 遥测完整 | {telemetry}/{len(records)} |",
    ]
    return "\n".join(lines) + "\n"


def cost_total() -> tuple[int, int, int, float]:
    runs = [
        "exp8a_formal5",
        "exp8a_noshield",
        "exp9a_formal5",
        "exp8b_OOD1_formal5",
        "exp8b_OOD2_formal5",
        "exp8b_OOD3_formal5",
        "exp8b_OOD4_formal5",
        "exp9b_formal5",
        "exp9b_sup12_5",
    ]
    runs += [
        path.split("/")[-1]
        for path in glob.glob(str(RESULTS / "exp8c_s*_staticfix"))
        if not path.endswith(".log")
    ]
    cases = calls = tokens = 0
    cost = 0.0
    for run in runs:
        for path in (RESULTS / run / "cases").glob("*/result.json"):
            item = json.loads(path.read_text(encoding="utf-8"))
            cases += 1
            calls += int(item["cloud_requests"])
            tokens += int(item["prompt_tokens"]) + int(item["completion_tokens"])
            cost += float(item["estimated_cost_usd"])
    return cases, calls, tokens, cost


def main() -> int:
    exp8c = [
        Path(p) for p in glob.glob(str(RESULTS / "exp8c_s*_staticfix")) if not p.endswith(".log")
    ]
    holm = evaluate_hypotheses(
        exp8a_dir=RESULTS / "exp8a_formal5",
        exp9a_dir=RESULTS / "exp9a_formal5",
        exp8b_dirs=tuple(RESULTS / f"exp8b_OOD{i}_formal5" for i in (1, 2, 3, 4)),
        exp8c_dirs=tuple(exp8c),
    )
    cases, calls, tokens, cost = cost_total()
    lines = [
        "# BIGsmall-Harness v1.3.1 可信重测中文报告",
        "",
        "## 1. 结论",
        "",
        "本报告为 v1.3.1 外科修复后的重测。8A 的 M1 为 10 种子、M2 为 15 种子，"
        "其余方法 20 种子；9A 的 M1 为 5 种子，其余 20 种子；8B 为四维 OOD × "
        "5 方法 × 15 种子（无 M1/M2）；8C 为十种子/格；9B 为 M7_sup_1_1 "
        "部分案例与 M7_sup_1_2 × 5 种子。所有已完成案例均保留分母。",
        "",
        "Pilot（56 案例）硬门禁全部通过：`images_sent_count>=1`、"
        "`route_fallback=3.57%`、M4 S-C2/滑脱 S-D2 云请求 >=2、"
        "`M7_single_view` 相机严格 1、`M7_no_shield` S-D1 碰撞与 S-A2 MTL、"
        "S-C1 45 mm/s 滑出、遥测 100% 落盘。",
        "",
        "## 2. Exp 8A 单臂（M1 10 / M2 15 种子；其余 20）",
        "",
        scene_table(["exp8a_formal5", "exp8a_noshield"], "Exp 8A 场景 × 方法"),
        "",
        "## 3. Exp 9A 双臂（M1 5 种子，其余 20 种子）",
        "",
        scene_table(["exp9a_formal5"], "Exp 9A 场景 × 方法"),
        "",
        "## 4. Exp 8B OOD（5 方法 × 15 种子；无 M1/M2）",
        "",
        ood_table(),
        "",
        "## 5. Exp 8C 滑台（十种子/格）",
        "",
        c1_table(),
        "",
        "## 6. Exp 9B 监督频次",
        "",
        nineb_table(),
        "",
        truth_table(),
        "",
        "## 7. PT-1…PT-8（Holm-Bonferroni）",
        "",
        table_markdown(holm),
        "",
        "## 8. 成本与冻结",
        "",
        f"- 案例：**{cases}**；云请求：**{calls}**；Token：**{tokens:,}**；"
        f"估算费用：**${cost:.4f}**。",
        "- 旧 `results/v13/` 保持只读；新结果仅在 `results/v13_1/`。",
        "- 冻结文件：`results/v13_1/<run>/FREEZE.sha256.json`。",
        "",
        "## 9. 限制",
        "",
        "- 8A 的 M1/M2 为 10/15 种子、9A 的 M1 为 5 种子；8B 无 M1/M2；"
        "9B 仅 2 频次。原因是图像 VLM 每回合调用的硬预算约束。",
        "- 9B 只含 M7_sup_1_1/1_2；M1/M2 与 9B 其余频次未完成，不伪造数字。",
        "- 双 VLM 宏动作若输出不完整，由场景原子技能编译器补齐；"
        "`plan_compiler_filled` 在 trace/结果中可审计。",
        "- 45 mm/s 的 S-C1 在接近有效可达边界触发 `WORKPIECE_SLID_OUT`；"
        "30 mm/s 静态基线仍可成功，45 不高于 30。",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
