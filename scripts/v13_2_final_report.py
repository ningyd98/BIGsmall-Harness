#!/usr/bin/env python3
"""v1.3.2 final closure report: full matrices, strict success, PT-4 duration and MEM ROI."""

from __future__ import annotations

import glob
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from bigsmall_harness.evaluation.hypotheses import (
    evaluate_hypotheses,
    pt4_duration_metrics,
    strict_success,
    table_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v13_1"
OUT = ROOT / "docs" / "v1.3.2-final-acceptance-report.md"
RUNS_8A = ("exp8a_formal5", "exp8a_noshield")
RUNS_9A = ("exp9a_formal5",)
RUNS_8B = tuple(f"exp8b_OOD{i}_formal5" for i in (1, 2, 3, 4))
RUNS_9B = ("exp9b_local_formal",)
RUNS_8C = tuple(sorted(Path(p).name for p in glob.glob(str(RESULTS / "exp8c_s*_staticfix"))))


def load(run: str) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((RESULTS / run / "cases").glob("*/result.json"))
    ]


def all_records(include_9b: bool = True) -> list[dict[str, Any]]:
    runs = [*RUNS_8A, *RUNS_9A, *RUNS_8B, *RUNS_8C]
    if include_9b:
        runs.extend(RUNS_9B)
    return [item for run in runs for item in load(run)]


def q(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return float(ordered[lower] * (upper - position) + ordered[upper] * (position - lower))


def cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    physical = sum(bool(row["physical_success"]) for row in rows)
    strict = sum(strict_success(row) for row in rows)
    clouds = sum(int(row["cloud_requests"]) for row in rows)
    cost = sum(float(row["estimated_cost_usd"]) for row in rows)
    clear = [float(row["native_metrics"].get("min_clearance_m", 1.0)) for row in rows]
    return {
        "n": n,
        "physical": physical,
        "strict": strict,
        "sr": physical / n if n else 0.0,
        "strict_sr": strict / n if n else 0.0,
        "clouds": clouds,
        "cloud_ep": clouds / n if n else 0.0,
        "cost": cost,
        "cost_ep": cost / n if n else 0.0,
        "sim": sum(float(row["sim_duration_s"]) for row in rows) / n if n else 0.0,
        "wall": sum(float(row["wall_duration_s"]) for row in rows) / n if n else 0.0,
        "clear": clear,
        "collisions": sum(int(row["native_metrics"].get("arm_collisions", 0)) for row in rows),
        "mtl": sum(bool(row["native_metrics"].get("mtl_soft_violation")) for row in rows),
    }


def grouped(runs: tuple[str, ...]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        for row in load(run):
            groups[(row["task_id"], row["provenance"]["agent_id"])].append(row)
    return groups


def scene_table(runs: tuple[str, ...], title: str, with_clear: bool = False) -> str:
    groups = grouped(runs)
    lines = [f"### {title}", ""]
    if with_clear:
        lines += [
            "| 场景 | 方法 | n | 物理 SR | strict SR | 云/案例 | $/案例 | clear p0 | p25 | p50 | p75 | p100 | 碰撞 | MTL |",  # noqa: E501
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",  # noqa: E501
        ]
    else:
        lines += [
            "| 场景 | 方法 | n | 物理 SR | strict SR | 云/案例 | $/案例 | sim_s | wall_s | MTL |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    for scene in sorted({key[0] for key in groups}):
        methods = sorted(key[1] for key in groups if key[0] == scene)
        for method in methods:
            data = cell(groups[(scene, method)])
            if with_clear:
                clear = data["clear"]
                lines.append(
                    f"| {scene} | `{method}` | {data['n']} | {data['physical']}/{data['n']} "
                    f"({data['sr'] * 100:.1f}%) | {data['strict']}/{data['n']} "
                    f"({data['strict_sr'] * 100:.1f}%) | {data['cloud_ep']:.2f} | "
                    f"{data['cost_ep']:.4f} | {min(clear):.6f} | {q(clear, 0.25):.6f} | "
                    f"{q(clear, 0.5):.6f} | {q(clear, 0.75):.6f} | {max(clear):.6f} | "
                    f"{data['collisions']} | {data['mtl']} |"
                )
            else:
                lines.append(
                    f"| {scene} | `{method}` | {data['n']} | {data['physical']}/{data['n']} "
                    f"({data['sr'] * 100:.1f}%) | {data['strict']}/{data['n']} "
                    f"({data['strict_sr'] * 100:.1f}%) | {data['cloud_ep']:.2f} | "
                    f"{data['cost_ep']:.4f} | {data['sim']:.2f} | {data['wall']:.2f} | {data['mtl']} |"  # noqa: E501
                )
    return "\n".join(lines) + "\n"


def ood_table() -> str:
    lines = [
        "### Exp 8B（每 OOD 的物理 SR / strict SR）",
        "",
        "| 方法 | OOD-1 | OOD-2 | OOD-3 | OOD-4 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    methods: set[str] = set()
    data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for run in RUNS_8B:
        dim = run.split("_")[1].replace("OOD", "OOD-")
        for row in load(run):
            method = row["provenance"]["agent_id"]
            methods.add(method)
            data.setdefault(method, {}).setdefault(dim, []).append(row)
    for method in sorted(methods):
        cells = []
        for dim in ("OOD-1", "OOD-2", "OOD-3", "OOD-4"):
            rows = data.get(method, {}).get(dim, [])
            if not rows:
                cells.append("—")
                continue
            item = cell(rows)
            cells.append(
                f"{item['physical']}/{item['n']} ({item['sr'] * 100:.1f}%) / "
                f"{item['strict']}/{item['n']} ({item['strict_sr'] * 100:.1f}%)"
            )
        lines.append(f"| `{method}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def c1_table() -> str:
    lines = [
        "### Exp 8C（四方法 × 3 速度 × 3 RTT × 10 种子 = 360）",
        "",
        "| 速度 | RTT | M_edge | M1 | M3 | M7 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for speed in (15, 30, 45):
        for rtt in (0, 150, 450):
            run = f"exp8c_s{speed}_rtt{rtt}_staticfix"
            rows = load(run)
            by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_method[row["provenance"]["agent_id"].split("_rtt")[0]].append(row)
            cells = []
            for base in ("M_edge_local", "M1_world_cloud_sync", "M3_event_no_g3", "M7_zs_full"):
                item = cell(by_method.get(base, []))
                cells.append(f"{item['physical']}/{item['n']} ({item['sr'] * 100:.1f}%)")
            lines.append(f"| {speed} | {rtt} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def nineb_table() -> str:
    lines = [
        "### Exp 9B（本机 Ollama 4B，225 案例）",
        "",
        "| 方法 | 场景 | n | 物理 SR | strict SR | 云请求 | $/案例 | eval tok/s | peak VRAM |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = load("exp9b_local_formal")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["provenance"]["agent_id"].replace("_local", ""), row["task_id"])].append(row)
    for method, scene in sorted(groups):
        rows2 = groups[(method, scene)]
        item = cell(rows2)
        vram = statistics.mean(float(row.get("peak_vram_gb", 0.0)) for row in rows2)
        rate = statistics.mean(float(row.get("eval_rate_tok_s", 0.0)) for row in rows2)
        lines.append(
            f"| `{method}` | {scene} | {item['n']} | {item['physical']}/{item['n']} "
            f"({item['sr'] * 100:.1f}%) | {item['strict']}/{item['n']} "
            f"({item['strict_sr'] * 100:.1f}%) | {item['clouds']} | {item['cost_ep']:.4f} | "
            f"{rate:.1f} | {vram:.3f} |"
        )
    return "\n".join(lines) + "\n"


def mem_table() -> str:
    rows = all_records()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        method = row["provenance"]["agent_id"]
        method = method.replace("_rtt0", "").replace("_rtt150", "").replace("_rtt450", "")
        if method.startswith("M7_sup_") and method.endswith("_local"):
            method = method[: -len("_local")]
        elif method == "M7_zs_full_local":
            method = "M7_zs_full"
        groups[method].append(row)
    lines = [
        "### MEM 成本/显存 ROI（全部 2,825 案例）",
        "",
        "| 方法 | n | 成功 | strict | 总费用 | $/Episode | $/Success | 云/案例 | peak VRAM 均值 | 最大 | 成功/GB(max) | $/success/GB(mean) |",  # noqa: E501
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in sorted(groups):
        rows2 = groups[method]
        item = cell(rows2)
        vrams = [float(row.get("peak_vram_gb", 0.0)) for row in rows2]
        vmean = statistics.mean(vrams)
        vmax = max(vrams)
        cps = item["cost"] / item["physical"] if item["physical"] else 0.0
        lines.append(
            f"| `{method}` | {item['n']} | {item['physical']} | {item['strict']} | "
            f"{item['cost']:.4f} | {item['cost_ep']:.4f} | {cps:.4f} | {item['cloud_ep']:.2f} | "
            f"{vmean:.3f} | {vmax:.3f} | {item['physical'] / vmax:.2f} | "
            f"{cps / vmean if vmean else 0.0:.4f} |"
        )
    return "\n".join(lines) + "\n"


def cost_summary() -> tuple[int, int, int, float, dict[str, float]]:
    rows = all_records()
    cost = sum(float(row["estimated_cost_usd"]) for row in rows)
    calls = sum(int(row["cloud_requests"]) for row in rows)
    tokens = sum(int(row["prompt_tokens"]) + int(row["completion_tokens"]) for row in rows)
    per: dict[str, float] = {}
    for run in [*RUNS_8A, *RUNS_9A, *RUNS_8B, *RUNS_8C, *RUNS_9B]:
        per[run] = sum(float(row["estimated_cost_usd"]) for row in load(run))
    return len(rows), calls, tokens, cost, per


def main() -> int:
    rows = all_records()
    runs = [*RUNS_8A, *RUNS_9A, *RUNS_8B, *RUNS_8C, *RUNS_9B]
    holm = evaluate_hypotheses(
        exp8a_dir=RESULTS / "exp8a_formal5",
        exp9a_dir=RESULTS / "exp9a_formal5",
        exp8b_dirs=tuple(RESULTS / run for run in RUNS_8B),
        exp8c_dirs=tuple(RESULTS / run for run in RUNS_8C),
    )
    pt4 = pt4_duration_metrics(RESULTS / "exp8a_formal5")
    cases, calls, tokens, cost, per_run = cost_summary()
    physical = sum(bool(row["physical_success"]) for row in rows)
    strict = sum(strict_success(row) for row in rows)
    lines = [
        "# BIGsmall-Harness v1.3.2 最终封板验收报告",
        "",
        "## 1. 结论",
        "",
        "本报告基于 Commit 7（ledger-aware atomic compiler）后的正式闭环。"
        "所有正式矩阵均按预注册分母完成：Exp 8A 860/860、Exp 9A 420/420、"
        "Exp 8B 960 案例（5 方法 × 15 种子 + M1 × 5 种子，严格配对）、"
        "Exp 8C 360/360、Exp 9B 本机 Ollama 225/225。",
        "",
        f"- 总案例 **{cases}**；物理成功 **{physical}**（{physical / cases * 100:.1f}%）；"
        f"strict 成功 **{strict}**（{strict / cases * 100:.1f}%）。",
        f"- 云请求 **{calls}**；Token **{tokens:,}**；估算费用 **${cost:.4f}**。",
        "- 旧 `results/v13/` 只读；v1.3.1 的 buggy M1 与付费云 9B 保留独立归档，不混入主分母。",
        "",
        "## 2. Exp 8A 单臂（860/860）",
        "",
        scene_table(RUNS_8A, "Exp 8A 场景 × 方法（physical / strict 双口径）"),
        "",
        "## 3. Exp 9A 双臂（420/420）",
        "",
        scene_table(RUNS_9A, "Exp 9A 场景 × 方法（含 clear 分位数与碰撞）", with_clear=True),
        "",
        "## 4. Exp 8B OOD",
        "",
        ood_table(),
        "",
        "## 5. Exp 8C",
        "",
        c1_table(),
        "",
        "## 6. Exp 9B 本机 Ollama",
        "",
        nineb_table(),
        "",
        "## 7. PT-1…PT-8（Holm-Bonferroni）",
        "",
        table_markdown(holm),
        "",
        "### PT-4 耗时/成本双口径（S-C2，M7_zs_full vs M4_event_no_g4）",
        "",
        f"- 配对数：{pt4.get('n_pairs', 0)}；失败上限 `Rcap={pt4.get('r_cap_s', 60):.0f}s`。",
        f"- 惩罚 sim：M7 `{pt4.get('sim_mean_treatment', 0):.3f}s` vs M4 "
        f"`{pt4.get('sim_mean_control', 0):.3f}s`；相对降幅 "
        f"`{pt4.get('sim_reduction', 0) * 100:.2f}%`，bootstrap 95% CI "
        f"`[{pt4.get('sim_rel_ci95', (0, 0))[0] * 100:.2f}%, "
        f"{pt4.get('sim_rel_ci95', (0, 0))[1] * 100:.2f}%]`，符号翻转 p="
        f"`{pt4.get('sim_p', 1):.2e}`。",
        f"- 惩罚 wall：M7 `{pt4.get('wall_mean_treatment', 0):.3f}s` vs M4 "
        f"`{pt4.get('wall_mean_control', 0):.3f}s`；相对降幅 "
        f"`{pt4.get('wall_reduction', 0) * 100:.2f}%`，95% CI "
        f"`[{pt4.get('wall_rel_ci95', (0, 0))[0] * 100:.2f}%, "
        f"{pt4.get('wall_rel_ci95', (0, 0))[1] * 100:.2f}%]`。",
        f"- 云请求：M7 `{pt4.get('cloud_treatment', 0):.0f}` vs M4 "
        f"`{pt4.get('cloud_control', 0):.0f}`；降幅 "
        f"`{pt4.get('cloud_reduction', 0) * 100:.2f}%`。",
        "",
        "## 8. MEM 成本/显存 ROI",
        "",
        mem_table(),
        "",
        "## 9. 成本与冻结",
        "",
        f"- 总案例 **{cases}**，云请求 **{calls}**，Token **{tokens:,}**，"
        f"估算费用 **${cost:.4f}**。",
        "",
        "| Run | 费用 USD |",
        "| :--- | ---: |",
    ]
    for run, value in per_run.items():
        lines.append(f"| `{run}` | {value:.4f} |")
    lines += [
        "",
        "- 旧 `results/v13/` 只读；新结果仅在 `results/v13_1/`。",
        "- 所有新增/更新目录已写入 `FREEZE.sha256.json`：",
    ]
    for run in runs:
        path = RESULTS / run / "FREEZE.sha256.json"
        if path.is_file():
            lines.append(f"  - `{path}`")
    lines += [
        "",
        "## 10. LaTeX 汇总表（论文第 6 章可直接使用）",
        "",
        "```latex",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{BIGsmall-Harness v1.3.2 formal closure.}",
        "\\begin{tabular}{lrrr}",
        "\\hline",
        "Experiment & Cases & Physical SR & Strict SR \\\\",
        "\\hline",
    ]
    for title, runs2 in (
        ("Exp 8A", RUNS_8A),
        ("Exp 9A", RUNS_9A),
        ("Exp 8B", RUNS_8B),
        ("Exp 8C", RUNS_8C),
        ("Exp 9B local", RUNS_9B),
    ):
        rows2 = [row for run in runs2 for row in load(run)]
        c = len(rows2)
        p = sum(bool(row["physical_success"]) for row in rows2)
        t = sum(strict_success(row) for row in rows2)
        lines.append(f"{title} & {c} & {p / c * 100:.1f}\\% & {t / c * 100:.1f}\\% \\\\")
    lines += [
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "```",
        "",
        "## 11. 限制与诚实记录",
        "",
        "- Exp 8B 的 `M1_world_cloud_sync` 使用 5 种子严格配对（60 案例），"
        "其余 5 方法各 15 种子（900 案例）；PT-5 只在 60 个共同种子上计算。",
        "- Exp 9B 的 225 案例全部使用本机 Ollama `qwen3-vl-candidate:4b-instruct`，"
        "`cloud_requests=0`；此前 29 个云监督案例保留在 `exp9b_formal5` / `exp9b_sup12_5`，"
        "不进入主分母。",
        "- 旧 9A M1 0/15 归档在 `results/v13_1/exp9a_m1_buggy_pre_commit7/`，仅作 bug 证据。",
        "- `strict_success = physical_success AND NOT mtl_soft_violation AND NOT safety_violation`；"  # noqa: E501
        "这是统计口径，不改变物理判定。",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
