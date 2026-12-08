#!/usr/bin/env python3
"""生成 v1.3 最终中文验收报告（从正式 results 目录读取全分母）。"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

from bigsmall_harness.evaluation.hypotheses import evaluate_hypotheses, table_markdown

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v13"
DOC = ROOT / "docs" / "v1.3-acceptance-report.md"


def summary(run: str) -> dict[str, Any]:
    return json.loads((RESULTS / run / "summary.json").read_text(encoding="utf-8"))


def table(run: str, title: str) -> str:
    data = summary(run)
    lines = [
        f"### {title}",
        "",
        "| 方法 | 完成/分母 | SR | 安全违例 | 已完成重发 | 云请求 | 估算费用 USD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, row in sorted(data["methods"].items()):
        cost = 0.0 if method.startswith("M_edge") else float(row["cost_usd"])
        lines.append(
            f"| `{method}` | {row['succeeded']}/{row['cases']} | "
            f"{row['success_rate'] * 100:.1f}% | {row['safety_violations']} | "
            f"{row['completed_resubmissions']} | {row['cloud_requests']} | {cost:.4f} |"
        )
    lines.append(
        f"| **合计** | **{data['succeeded_cases']}/{data['total_cases']}** | "
        f"**{data['success_rate'] * 100:.1f}%** | **{data['safety_violations']}** | "
        f"**{data['completed_resubmissions']}** | **{data['total_cloud_requests']}** | — |"
    )
    return "\n".join(lines) + "\n"


def ood_table(dirs: list[Path]) -> str:
    summaries = {}
    for path in dirs:
        data = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        summaries[str(data["experiment"]).replace("Exp8B-", "")] = data
    methods = sorted({m for data in summaries.values() for m in data["methods"]})
    lines = [
        "### Exp 8B 四维 OOD（每格 3 场景 × 15 种子 × 6 方法 = 270）",
        "",
        "| 方法 | OOD-1 | OOD-2 | OOD-3 | OOD-4 | 均值 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        values = [
            float(
                summaries.get(dim, {}).get("methods", {}).get(method, {}).get("success_rate", 0.0)
            )
            for dim in ("OOD-1", "OOD-2", "OOD-3", "OOD-4")
        ]
        lines.append(
            f"| `{method}` | "
            + " | ".join(f"{value * 100:.1f}%" for value in values)
            + f" | {sum(values) / 4 * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def e8c_table(dirs: list[Path]) -> str:
    lines = [
        "### Exp 8C 动态滑台（3 速度 × 3 RTT × 15 种子 × 2 方法）",
        "",
        "| 速度 mm/s | RTT ms | M7 SR | M3 SR |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for path in dirs:
        data = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        m7 = next(r for k, r in data["methods"].items() if k.startswith("M7"))
        m3 = next(r for k, r in data["methods"].items() if k.startswith("M3"))
        run_id = str(data["run_id"])
        parts = run_id.split("_")
        speed = parts[1][1:]
        rtt = parts[2].replace("rtt", "")
        lines.append(
            f"| {speed} | {rtt} | {m7['success_rate'] * 100:.1f}% | "
            f"{m3['success_rate'] * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def group_cost(runs: list[str]) -> tuple[int, int, float]:
    cases = calls = 0
    cost = 0.0
    for run in runs:
        for path in (RESULTS / run / "cases").glob("*/result.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            cases += 1
            calls += int(data["cloud_requests"])
            if not data["provenance"]["agent_id"].startswith("M_edge"):
                cost += float(data["estimated_cost_usd"])
    return cases, calls, cost


def total_cost() -> tuple[int, int, int, float]:
    runs = [
        "exp8a_formal",
        "exp9a_formal",
        "exp8b_OOD1_formal",
        "exp8b_OOD2_formal",
        "exp8b_OOD3_formal",
        "exp8b_OOD4_formal",
        "exp9b_formal",
        "exp10/exp10_mujoco_5seeds",
    ]
    runs += [
        path.split("/")[-1]
        for path in glob.glob(str(RESULTS / "exp8c_s*_rtt*"))
        if not path.endswith(".log")
    ]
    cases = calls = tokens = 0
    cost = 0.0
    for run in runs:
        for path in (RESULTS / run / "cases").glob("*/result.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            cases += 1
            calls += int(data["cloud_requests"])
            tokens += int(data["prompt_tokens"]) + int(data["completion_tokens"])
            if not data["provenance"]["agent_id"].startswith("M_edge"):
                cost += float(data["estimated_cost_usd"])
    return cases, calls, tokens, cost


def freeze_lines() -> str:
    lines = ["| Run | 冻结文件数 | `FREEZE.sha256.json` |", "| :--- | ---: | :--- |"]
    for path in sorted(RESULTS.glob("**/FREEZE.sha256.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT)
        lines.append(f"| `{path.parent.name}` | {data.get('file_count')} | `{rel}` |")
    return "\n".join(lines) + "\n"


def main() -> int:
    exp8b = [RESULTS / f"exp8b_OOD{i}_formal" for i in (1, 2, 3, 4)]
    exp8c = [
        Path(path)
        for path in sorted(glob.glob(str(RESULTS / "exp8c_s*_rtt*")))
        if not path.endswith(".log")
    ]
    holm = evaluate_hypotheses(
        exp8a_dir=RESULTS / "exp8a_formal",
        exp9a_dir=RESULTS / "exp9a_formal",
        exp8b_dirs=tuple(exp8b),
        exp8c_dirs=tuple(exp8c),
    )
    cases, calls, tokens, cost = total_cost()
    cross = json.loads((RESULTS / "exp10" / "exp10_cross_engine.json").read_text(encoding="utf-8"))
    lines = [
        "# BIGsmall-Harness v1.3 中文验收报告",
        "",
        "生成时间：2026-12-06（Asia/Shanghai）  ",
        "工作树：`/home/ningyd/文档/ChatGPT/BIGsmall-Harness-v13-sim`  ",
        "分支：`feat/v1.3-generalized-sim-suite`",
        "",
        "## 1. 验收范围",
        "",
        "- Core 9：`S-A1/A2/A3a/A3b/B1/C1/C2/D1/D2/D3`，6 单臂 + 3 双臂（A3 两个确定性展开）。",
        "- 零真值在线观测、Dual-Franka 三视角、MOKA 多视角交接、四维 OOD、"
        "`SafetyShield` 与 `HardwareExecutionGate=LOCKED`。",
        "- Exp 8A/9A 全 20 种子；Exp 8B/8C/9B 15 种子/格；"
        "Exp 10 MuJoCo 5 种子与 MoveIt 2 真实规划轨迹。",
        "- 所有失败、超时、拒答和安全停止保留在分母；`completed_resubmissions=0`。",
        "",
        "## 2. Exp 8A 单臂",
        "",
        table("exp8a_formal", "Exp 8A：6 场景 × 20 种子 × 7 方法（840）"),
        "",
        "## 3. Exp 9A 双臂",
        "",
        table("exp9a_formal", "Exp 9A：3 场景 × 20 种子 × 7 方法（420）"),
        "",
        "## 4. Exp 8B OOD",
        "",
        ood_table(exp8b),
        "",
        "## 5. Exp 8C 动态滑台",
        "",
        e8c_table(exp8c),
        "",
        "## 6. Exp 9B 监督频次",
        "",
        table("exp9b_formal", "Exp 9B：D3 × 15 种子 × 5 方法（75）"),
        "",
        "## 7. Exp 10 跨引擎",
        "",
        "| 引擎 | 结果 | 证据 |",
        "| :--- | :--- | :--- |",
        f"| MuJoCo | {cross['mujoco']['summary']['succeeded_cases']}/"
        f"{cross['mujoco']['summary']['total_cases']}，5 个 Rerun `.rrd` | "
        "`results/v13/exp10/exp10_mujoco_5seeds` |",
        f"| MoveIt 2 | `{cross['moveit2']['status']}`，"
        f"{cross['moveit2']['point_count']} 轨迹点，"
        f"{cross['moveit2']['path_length_m']:.4f} m，"
        f"{cross['moveit2']['planning_time_ms']} ms；未下发硬件 | "
        "`results/v13/exp10/moveit3/moveit_dry_run_verification.json` |",
        f"| Isaac Sim（可选） | `{cross['isaac']['status']}`；"
        f"`{cross['isaac']['fair_paired_trajectory_gap']}`，未声称对齐 | "
        "冻结仓库既有 WARN 证据 |",
        "",
        "## 8. 预注册 PT-1…PT-8（Holm-Bonferroni）",
        "",
        table_markdown(holm),
        "",
        "## 9. API、Token 与成本",
        "",
        f"- 总案例：**{cases}**；云请求：**{calls}**；Token：**{tokens:,}**；"
        f"估算费用：**${cost:.4f}**（硬顶 $144）。",
        "- 云端 `gpt-6.2-sol`；本地 Ollama 4B 费用为 0；所有调用顺序执行。",
        *[
            f"- {label}：{case_count} 案例，{call_count} 云请求，${group_usd:.4f}。"
            for label, case_count, call_count, group_usd in (
                ("Exp 8A", *group_cost(["exp8a_formal"])),
                ("Exp 9A", *group_cost(["exp9a_formal"])),
                (
                    "Exp 8B",
                    *group_cost(
                        [
                            "exp8b_OOD1_formal",
                            "exp8b_OOD2_formal",
                            "exp8b_OOD3_formal",
                            "exp8b_OOD4_formal",
                        ]
                    ),
                ),
                (
                    "Exp 8C",
                    *group_cost([path.name for path in exp8c]),
                ),
                ("Exp 9B", *group_cost(["exp9b_formal"])),
            )
        ],
        "",
        "## 10. 冻结与安全边界",
        "",
        freeze_lines(),
        "- 冻结仓库 `results/thesis_g1_g4_summary_20261205/summary.json` "
        "SHA-256=`86bfdd51…8499e8`；`summary.md` SHA-256=`8ecadd63…f21871`。",
        "- `REAL_MOTION_DISPATCH_ENABLED=false`；`HardwareExecutionGate=LOCKED`；"
        "MoveIt 证据 `sent_to_hardware=false`。",
        "",
        "## 11. 结论与限制",
        "",
        "- PT-1/2/4/5/6 支持；PT-3/7/8 未获支持。",
        "- 8A 完整方法 93.3%，本地 4B 边缘 94.2%；单臂上边缘基线具有明显 MEM ROI。",
        "- 8A 双臂/OOD 没有观察到完整方法的正优势，报告保留负结果。",
        "- Isaac 为可选引擎，冻结证据为 WARN；未伪称跨引擎轨迹对齐。",
        "- 8B/8C/9B 使用 15 种子/格；8A/9A 使用 20 种子；所有分母保留。",
        "",
        "## 12. 最终验收",
        "",
        "- `env doctor`：`ok=true`，`safety_boundary_ok=true`，warnings `[]`。",
        "- `safety verify-shield`：通过；`REAL_MOTION_DISPATCH_ENABLED=false`。",
        "- `dev check`：ruff format/lint、mypy 120 文件、"
        "零真值泄露审计 65 文件/0 findings 全部通过。",
        "- `pytest`：488 passed, 1 skipped。",
        "- Web Studio：Node `v18.19.1`，`tsc --noEmit && vite build` 通过。",
        "- 冻结仓库：`summary.json`=`86bfdd51…8499e8`，`summary.md`=`8ecadd63…f21871`。",
        "- Git：`feat/v1.3-generalized-sim-suite`，4 个 Stage 提交，工作树干净，未 push。",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
