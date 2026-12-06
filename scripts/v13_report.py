#!/usr/bin/env python3
"""从 v1.3 实验目录生成论文级 Markdown / LaTeX 表格与 Holm 表。"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from bigsmall_harness.evaluation.hypotheses import evaluate_hypotheses, table_markdown


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def method_table(summary: dict[str, Any], title: str) -> str:
    lines = [
        f"### {title}",
        "",
        "| 方法 | 完成/分母 | SR | 安全违例 | 已完成重发 | 云请求 | "
        "Token | 估计费用 USD | 每成功费用 USD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, row in sorted(summary.get("methods", {}).items()):
        cost = 0.0 if method.startswith("M_edge") else float(row["cost_usd"])
        per_success = cost / row["succeeded"] if row.get("succeeded") else float("inf")
        counts = f"{row['succeeded']}/{row['cases']}"  # noqa: E501
        success_text = f"{row['success_rate'] * 100:.1f}%"
        lines.append(
            f"| `{method}` | {counts} | {success_text} | "
            f"{row['safety_violations']} | {row['completed_resubmissions']} | "
            f"{row['cloud_requests']} | {row['tokens']} | {cost:.4f} | "
            f"{per_success:.4f} |"
        )
    return "\n".join(lines) + "\n"


def ood_table(summaries: dict[str, dict[str, Any]], base: dict[str, Any]) -> str:
    methods = sorted(
        {method for summary in summaries.values() for method in summary.get("methods", {})}
    )
    lines = [
        "### Exp 8B 四维 OOD 保持率",
        "",
        "| 方法 | OOD-1 | OOD-2 | OOD-3 | OOD-4 | 均值 | 保持率 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in methods:
        values = []
        for dimension in ("OOD-1", "OOD-2", "OOD-3", "OOD-4"):
            row = summaries.get(dimension, {}).get("methods", {}).get(method, {})
            values.append(float(row.get("success_rate", 0.0)))
        clean_row = base.get("methods", {}).get(method)
        if clean_row is None and method.startswith("M7"):
            clean_row = base.get("methods", {}).get("M7_zs_full")
        if clean_row is None and method.startswith("M_edge"):
            clean_row = base.get("methods", {}).get("M_edge_local")
        clean = float((clean_row or {}).get("success_rate", 0.0))
        mean = sum(values) / len(values)
        retention = mean / clean if clean else 0.0
        cell = " | ".join(f"{value * 100:.1f}%" for value in values)
        lines.append(f"| `{method}` | {cell} | {mean * 100:.1f}% | {retention * 100:.1f}% |")
    return "\n".join(lines) + "\n"


def latex_table(summary: dict[str, Any], caption: str, label: str) -> str:
    rows = []
    for method, row in sorted(summary.get("methods", {}).items()):
        cost = 0.0 if method.startswith("M_edge") else float(row["cost_usd"])
        per_success = cost / row["succeeded"] if row.get("succeeded") else 0.0
        rows.append(
            f"{method.replace('_', '\\_')} & {row['succeeded']}/{row['cases']} & "  # noqa: E501
            f"{row['success_rate'] * 100:.1f}\\% & {row['safety_violations']} & "
            f"{row['cloud_requests']} & {cost:.3f} & "
            f"{per_success:.3f} \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\begin{{tabular}}{{lrrrrrr}}
\\hline
方法 & 成功/分母 & SR & 安全违例 & 云请求 & 费用 & 每成功费用 \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
\\end{{table}}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp8a", type=Path, required=True)
    parser.add_argument("--exp9a", type=Path, required=True)
    parser.add_argument("--exp8b", type=Path, action="append", default=[])
    parser.add_argument("--exp8c", type=Path, action="append", default=[])
    parser.add_argument("--exp9b", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    exp8a = load_summary(args.exp8a)
    exp9a = load_summary(args.exp9a)
    sections = [
        "# BIGsmall-Harness v1.3 实验正式汇总（全分母）",
        "",
        f"- Exp 8A 总分母：{exp8a['total_cases']}，完成：{exp8a['succeeded_cases']}",
        f"- Exp 9A 总分母：{exp9a['total_cases']}，完成：{exp9a['succeeded_cases']}",
        f"- 安全违例：8A={exp8a['safety_violations']} / 9A={exp9a['safety_violations']}",
        f"- `completed_resubmissions`：8A={exp8a['completed_resubmissions']} / "
        f"9A={exp9a['completed_resubmissions']}",
        "",
        method_table(exp8a, "Exp 8A 单臂 6 场景主表"),
        method_table(exp9a, "Exp 9A 双臂 3 场景主表"),
    ]
    if args.exp8b:
        ood_dirs = {}
        for path in args.exp8b:
            summary = load_summary(path)
            dimension = summary.get("experiment", "").replace("Exp8B-", "")
            ood_dirs[dimension] = summary
        sections.append(ood_table(ood_dirs, exp8a))
    if args.exp8c:
        sections.append("### Exp 8C 动态滑台视觉伺服（5 种子/格）")
        sections.append("| 速度 mm/s | RTT ms | M7 SR | M3 SR |")
        sections.append("| ---: | ---: | ---: | ---: |")
        for path in args.exp8c:
            summary = load_summary(path)
            methods = summary.get("methods", {})
            m7 = next((r for k, r in methods.items() if k.startswith("M7")), {})
            m3 = next((r for k, r in methods.items() if k.startswith("M3")), {})
            run_id = str(summary.get("run_id", ""))
            matched = re.search(r"s(\d+)_rtt(\d+)", run_id)
            speed = matched.group(1) if matched else "?"
            rtt = matched.group(2) if matched else "?"
            sections.append(
                f"| {speed} | {rtt} | {m7.get('success_rate', 0) * 100:.1f}% | "
                f"{m3.get('success_rate', 0) * 100:.1f}% |"
            )
    if args.exp9b:
        summary = load_summary(args.exp9b)
        sections.append("### Exp 9B 监督频次（5 种子）")
        sections.append("| 方法 | 完成/分母 | SR |")
        sections.append("| :--- | ---: | ---: |")
        for method, row in sorted(summary.get("methods", {}).items()):
            sections.append(
                f"| `{method}` | {row['succeeded']}/{row['cases']} | {row['success_rate'] * 100:.1f}% |"  # noqa: E501
            )  # noqa: E501
    table = evaluate_hypotheses(
        exp8a_dir=args.exp8a,
        exp9a_dir=args.exp9a,
        exp8b_dirs=tuple(args.exp8b),
        exp8c_dirs=tuple(args.exp8c),
    )
    sections.append("### 预注册 PT-1…PT-8（Holm-Bonferroni, FWER α=0.05）")
    sections.append(table_markdown(table))
    markdown = "\n".join(sections) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    tex = "\n".join(
        [
            latex_table(exp8a, "Exp 8A 单臂主结果", "tab:exp8a"),
            latex_table(exp9a, "Exp 9A 双臂主结果", "tab:exp9a"),
        ]
    )
    (args.output.parent / "tables.tex").write_text(tex, encoding="utf-8")
    (args.output.parent / "pt_holm.json").write_text(
        table.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
