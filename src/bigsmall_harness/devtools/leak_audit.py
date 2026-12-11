"""AST-based Zero-Ground-Truth-Leakage auditor for online perception, gating, and agent modules."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_GT_NAMES: frozenset[str] = frozenset(
    {
        "oracle_label",
        "object_position_m",
        "qpos",
        "qvel",
        "ground_truth",
        "fault_injection_truth",
        "gt_top_center",
    }
)

DEFAULT_ONLINE_SCAN_PATHS: tuple[str, ...] = (
    "src/bigsmall_harness/core/evidence.py",
    "src/bigsmall_harness/core/recovery.py",
    "src/bigsmall_harness/core/sim_faults.py",
    "src/bigsmall_harness/runtime",
    "src/bigsmall_harness/middleware",
    "src/bigsmall_harness/tools/toolkit.py",
    "src/bigsmall_harness/tools/mcp_bridge.py",
    "src/bigsmall_harness/app",
    "src/bigsmall_harness/drivers",
    "src/bigsmall_harness/perception",
    "src/bigsmall_harness/perception/everyday_contact.py",
    "src/bigsmall_harness/evaluation/app_runner.py",
    "src/bigsmall_harness/envs/generalized_mujoco/observation.py",
    "src/bigsmall_harness/envs/generalized_mujoco/contact_motion.py",
    "src/bigsmall_harness/envs/generalized_mujoco/everyday_suite.py",
    "src/bigsmall_harness/skills",
    "src/bigsmall_harness/policies",
    "src/bigsmall_harness/models",
    "src/bigsmall_harness/studio",
    "src/bigsmall_harness/envs/bigsmall_franka.py",
    "src/bigsmall_harness/envs/mujoco_rgbd.py",
    "apps/tabletop_arm_workstation/skills.py",
)

_MUJOCO_PRIVATE_FIELDS = frozenset({"_scene", "scene_parameters", "_data", "xpos"})


def _online_nodes(tree: ast.Module, allow_offline_evaluator: bool) -> Iterator[ast.AST]:
    for top_level in tree.body:
        if (
            allow_offline_evaluator
            and isinstance(top_level, ast.ClassDef)
            and top_level.name == "BigSmallFrankaAdapter"
        ):
            for member in top_level.body:
                if not isinstance(member, ast.FunctionDef) or member.name != "evaluate_offline":
                    yield from ast.walk(member)
        else:
            yield from ast.walk(top_level)


@dataclass(frozen=True)
class LeakFinding:
    file: str
    line: int
    symbol: str
    kind: str


@dataclass(frozen=True)
class LeakAuditReport:
    ok: bool
    files_scanned: int
    findings: tuple[LeakFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "files_scanned": self.files_scanned,
            "findings": [asdict(f) for f in self.findings],
        }


def audit_python_file(path: Path) -> list[LeakFinding]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    mujoco = path.name in {"bigsmall_franka.py", "mujoco_rgbd.py"}
    everyday = path.name in {"contact_motion.py", "everyday_contact.py", "everyday_suite.py"}
    model_truth = {"xpos", "xquat", "cfrc_ext", "contact"}
    findings: list[LeakFinding] = []
    for node in _online_nodes(tree, path.name == "bigsmall_franka.py"):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_GT_NAMES:
            findings.append(
                LeakFinding(file=str(path), line=node.lineno, symbol=node.id, kind="name")
            )
        elif isinstance(node, ast.Attribute) and (
            node.attr in FORBIDDEN_GT_NAMES
            or (mujoco and isinstance(node.ctx, ast.Load) and node.attr in _MUJOCO_PRIVATE_FIELDS)
            or (everyday and node.attr in model_truth)
        ):
            findings.append(
                LeakFinding(file=str(path), line=node.lineno, symbol=node.attr, kind="attribute")
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_GT_NAMES:
                findings.append(
                    LeakFinding(
                        file=str(path), line=node.lineno, symbol=node.value, kind="string_key"
                    )
                )
    return findings


def run_leak_audit(
    repo_root: Path,
    *,
    relative_paths: tuple[str, ...] = DEFAULT_ONLINE_SCAN_PATHS,
) -> LeakAuditReport:
    root = repo_root.resolve()
    files: list[Path] = []
    for rel in relative_paths:
        target = root / rel
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(p for p in target.rglob("*.py") if "__pycache__" not in p.parts))

    all_findings: list[LeakFinding] = []
    for file_path in files:
        all_findings.extend(audit_python_file(file_path))

    return LeakAuditReport(
        ok=len(all_findings) == 0,
        files_scanned=len(files),
        findings=tuple(all_findings),
    )
