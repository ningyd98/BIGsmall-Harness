from __future__ import annotations

from pathlib import Path

import pytest

from bigsmall_harness.icl import (
    ContextExports,
    build_package,
    inspect_package,
    make_icl_tools,
    materialize_package,
    snapshot_workspace,
    verify_package,
)
from bigsmall_harness.tools import Toolkit


def test_icl_package_deterministic_verify_tamper_and_lineage(tmp_path: Path) -> None:
    src = tmp_path / "src_materials"
    src.mkdir()
    (src / "TASK.md").write_text("# Task Guide\nGrasp block gently.\n", encoding="utf-8")
    (src / "recovery.md").write_text("On slip, re-observe and retry.\n", encoding="utf-8")

    exports = ContextExports(memory=(("Task", "TASK.md"),), skills=("recovery.md",))
    pkg_a = build_package(src, tmp_path / "pkg-a", package_id="ref-v1", exports=exports)
    pkg_b = build_package(src, tmp_path / "pkg-b", package_id="ref-v1", exports=exports)
    assert pkg_a.manifest_sha256 == pkg_b.manifest_sha256

    verified = verify_package(pkg_a.root)
    assert verified.manifest_sha256 == pkg_a.manifest_sha256
    assert "Grasp block gently." in verified.render_memory_context()

    summary = inspect_package(pkg_a.root)
    assert summary["file_count"] == 2

    # Mount read-only tools into Toolkit
    tk = Toolkit()
    for spec in make_icl_tools(pkg_a.root, name_prefix="ref"):
        tk.add_tool(spec)
    listed = tk.execute_tool("ref_list")
    assert listed.ok and listed.readonly and "TASK.md" in listed.content
    read_res = tk.execute_tool("ref_read_text", {"path": "TASK.md"})
    assert read_res.ok and "Task Guide" in read_res.content

    # Materialize, edit, and snapshot lineage
    ws = materialize_package(
        pkg_a.root,
        tmp_path / "work-copy",
        receipt_path=tmp_path / "work-receipt.json",
    )
    (ws / "TASK.md").write_text("# Task Guide v2\nCheck depth MAD first.\n", encoding="utf-8")
    pkg_v2 = snapshot_workspace(
        tmp_path / "work-receipt.json",
        tmp_path / "pkg-v2",
        package_id="ref-v2",
    )
    assert pkg_v2.metadata["icl"]["parent_manifest_sha256"] == pkg_a.manifest_sha256
    assert pkg_v2.manifest_sha256 != pkg_a.manifest_sha256

    # Tamper detection (modified file and extra file)
    (pkg_a.payload_root / "TASK.md").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_package(pkg_a.root)

    (pkg_b.payload_root / "rogue.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="undeclared extra files"):
        verify_package(pkg_b.root)
