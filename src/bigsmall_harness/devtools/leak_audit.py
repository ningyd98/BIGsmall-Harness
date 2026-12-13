"""AST-based Zero-Ground-Truth-Leakage auditor for online perception, gating, and agent modules."""

from __future__ import annotations

import ast
import re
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
    "src/bigsmall_harness/integrations/robodojo",
    "integrations/robodojo/xpolicy",
    "integrations/robodojo/xpolicy_v17",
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

_ROBODOJO_PRIVATE_FIELDS = frozenset(
    {
        "actor_root_state_w",
        "root_state_w",
        "root_physx_view",
        "contact_forces",
        "reward_manager",
        "eval_layout",
        "object_pose",
        "object_poses",
    }
)
_ROBODOJO_DECLARATIVE_SUFFIXES = {".sh", ".yml", ".yaml"}


_ROBODOJO_FORBIDDEN = FORBIDDEN_GT_NAMES | _ROBODOJO_PRIVATE_FIELDS


def _is_robodojo_source(path: Path) -> bool:
    return "robodojo" in path.parts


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
    robodojo = _is_robodojo_source(path)
    forbidden = _ROBODOJO_FORBIDDEN if robodojo else FORBIDDEN_GT_NAMES
    findings: list[LeakFinding] = []
    for node in _online_nodes(tree, path.name == "bigsmall_franka.py"):
        if isinstance(node, ast.Name) and node.id.casefold() in forbidden:
            findings.append(
                LeakFinding(file=str(path), line=node.lineno, symbol=node.id, kind="name")
            )
        elif isinstance(node, ast.Attribute) and (
            node.attr.casefold() in forbidden
            or (mujoco and isinstance(node.ctx, ast.Load) and node.attr in _MUJOCO_PRIVATE_FIELDS)
            or (everyday and node.attr in model_truth)
        ):
            findings.append(
                LeakFinding(file=str(path), line=node.lineno, symbol=node.attr, kind="attribute")
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*", node.value) if robodojo else [node.value]
            for token in tokens:
                if token.casefold() in forbidden:
                    findings.append(LeakFinding(str(path), node.lineno, token, "string_key"))
    return findings


def run_leak_audit(
    repo_root: Path,
    *,
    relative_paths: tuple[str, ...] = DEFAULT_ONLINE_SCAN_PATHS,
) -> LeakAuditReport:
    root = repo_root.resolve()
    files: set[Path] = set()
    for rel in relative_paths:
        target = root / rel
        candidates = target.rglob("*") if target.is_dir() else (target,)
        for path in candidates:
            declarative = (
                _is_robodojo_source(path) and path.suffix in _ROBODOJO_DECLARATIVE_SUFFIXES
            )
            if (path.suffix == ".py" or declarative) and path.is_file():
                files.add(path)

    all_findings: list[LeakFinding] = []
    for file_path in sorted(files):
        if file_path.suffix == ".py":
            all_findings.extend(audit_python_file(file_path))
        else:
            # The launch scripts and deployment YAML also run on the policy path.
            # Scan tokens, including components of paths such as Assets/Eval_Layout.
            for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
                for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", line):
                    if token.casefold() in _ROBODOJO_FORBIDDEN:
                        all_findings.append(LeakFinding(str(file_path), line_no, token, "token"))

    return LeakAuditReport(
        ok=len(all_findings) == 0,
        files_scanned=len(files),
        findings=tuple(all_findings),
    )
