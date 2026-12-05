"""Hash-frozen ICL Knowledge Package engine modeled on SenseNova-RoboRSI (roborsi-icl)."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bigsmall_harness.tools.toolkit import LocalToolSpec, ToolResult, readonly

MANIFEST_FILENAME = "manifest.json"
PAYLOAD_DIRNAME = "payload"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ContextExports:
    """Explicitly exported paths within payload/ that enter agent context."""

    memory: tuple[tuple[str, str], ...] = ()
    skills: tuple[str, ...] = ()
    helpers: tuple[str, ...] = ()
    initial_context: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory": [{"title": title, "path": path} for title, path in self.memory],
            "skills": list(self.skills),
            "helpers": list(self.helpers),
            "initial_context": list(self.initial_context),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ContextExports:
        mem = tuple((str(item["title"]), str(item["path"])) for item in raw.get("memory", []))
        return cls(
            memory=mem,
            skills=tuple(str(x) for x in raw.get("skills", [])),
            helpers=tuple(str(x) for x in raw.get("helpers", [])),
            initial_context=tuple(str(x) for x in raw.get("initial_context", [])),
        )

    def all_paths(self) -> tuple[str, ...]:
        paths = [p for _, p in self.memory]
        paths.extend(self.skills)
        paths.extend(self.helpers)
        paths.extend(self.initial_context)
        return tuple(paths)


@dataclass(frozen=True)
class KnowledgePackage:
    root: Path
    package_id: str
    manifest_sha256: str
    exports: ContextExports
    files: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def payload_root(self) -> Path:
        return self.root / PAYLOAD_DIRNAME

    def render_memory_context(self, *, max_chars: int = 8000) -> str:
        sections: list[str] = []
        for title, rel in self.exports.memory:
            text = (self.payload_root / rel).read_text(encoding="utf-8")
            sections.append(f"## {title}\n{text.strip()}")
        combined = "\n\n".join(sections)
        return combined[:max_chars]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_rel_path(rel: str) -> str:
    norm = Path(rel).as_posix()
    if not norm or norm.startswith("/") or ".." in Path(norm).parts:
        raise ValueError(f"unsafe relative path in ICL package: {rel!r}")
    return norm


def _collect_source_files(source_dir: Path) -> list[Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"ICL source directory not found: {source_dir}")
    collected: list[Path] = []
    for item in sorted(source_dir.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"symlinks are forbidden in ICL packages: {item}")
        if "__pycache__" in item.parts or item.suffix == ".pyc":
            raise ValueError(f"Python bytecode is forbidden in ICL payload: {item}")
        if item.is_file():
            collected.append(item)
        elif not item.is_dir():
            raise ValueError(f"special file is forbidden in ICL package: {item}")
    if not collected:
        raise ValueError(f"ICL source directory is empty: {source_dir}")
    return collected


def build_package(
    source_dir: Path,
    destination: Path,
    *,
    package_id: str,
    exports: ContextExports | None = None,
    metadata: dict[str, Any] | None = None,
) -> KnowledgePackage:
    """Create a deterministic, timestamp-free, SHA-256 frozen ICL package."""
    src = source_dir.resolve()
    dst = destination.resolve()
    if dst.exists():
        raise FileExistsError(f"ICL destination already exists: {dst}")
    if dst.is_relative_to(src) or src.is_relative_to(dst):
        raise ValueError("ICL source and destination directories must not overlap")

    files = _collect_source_files(src)
    exp = exports or ContextExports()
    for rel in exp.all_paths():
        norm = _validate_rel_path(rel)
        if not (src / norm).is_file():
            raise FileNotFoundError(f"declared export path missing in source: {norm}")

    payload_root = dst / PAYLOAD_DIRNAME
    payload_root.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    for file_path in files:
        rel = file_path.relative_to(src).as_posix()
        target = payload_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, target)
        hashes[rel] = _sha256_file(target)

    # Deterministic canonical manifest: never embeds wall-clock timestamps.
    manifest_obj: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "package_id": package_id,
        "exports": exp.to_dict(),
        "files": dict(sorted(hashes.items())),
        "metadata": dict(metadata or {}),
    }
    manifest_bytes = (
        json.dumps(manifest_obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    (dst / MANIFEST_FILENAME).write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    return KnowledgePackage(
        root=dst,
        package_id=package_id,
        manifest_sha256=digest,
        exports=exp,
        files=hashes,
        metadata=dict(metadata or {}),
    )


def verify_package(package_dir: Path) -> KnowledgePackage:
    """Verify manifest integrity, every payload file SHA-256, and reject extra/missing files."""
    root = package_dir.resolve()
    manifest_path = root / MANIFEST_FILENAME
    payload_root = root / PAYLOAD_DIRNAME
    if not manifest_path.is_file() or not payload_root.is_dir():
        raise FileNotFoundError(f"invalid ICL package directory: {root}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    raw = json.loads(manifest_bytes.decode("utf-8"))
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported ICL schema_version: {raw.get('schema_version')!r}")

    expected_files: dict[str, str] = dict(raw["files"])
    actual_paths = _collect_source_files(payload_root)
    actual_rels = {p.relative_to(payload_root).as_posix() for p in actual_paths}
    expected_rels = set(expected_files)

    missing = sorted(expected_rels - actual_rels)
    extra = sorted(actual_rels - expected_rels)
    if missing:
        raise ValueError(f"ICL package missing files: {missing}")
    if extra:
        raise ValueError(f"ICL package contains undeclared extra files: {extra}")

    for rel, expected_hash in expected_files.items():
        actual_hash = _sha256_file(payload_root / rel)
        if actual_hash != expected_hash:
            raise ValueError(
                f"ICL hash mismatch for {rel}: expected={expected_hash} actual={actual_hash}"
            )

    exports = ContextExports.from_dict(raw.get("exports", {}))
    for rel in exports.all_paths():
        norm = _validate_rel_path(rel)
        if norm not in expected_files:
            raise ValueError(f"ICL export not present in manifest files: {norm}")

    return KnowledgePackage(
        root=root,
        package_id=str(raw["package_id"]),
        manifest_sha256=manifest_sha,
        exports=exports,
        files=expected_files,
        metadata=dict(raw.get("metadata", {})),
    )


def inspect_package(package_dir: Path) -> dict[str, Any]:
    pkg = verify_package(package_dir)
    total_bytes = sum((pkg.payload_root / rel).stat().st_size for rel in pkg.files)
    return {
        "package_id": pkg.package_id,
        "root": str(pkg.root),
        "manifest_sha256": pkg.manifest_sha256,
        "file_count": len(pkg.files),
        "total_bytes": total_bytes,
        "exports": pkg.exports.to_dict(),
        "metadata": pkg.metadata,
        "files": sorted(pkg.files),
    }


def materialize_package(
    package_dir: Path,
    workspace_dir: Path,
    *,
    receipt_path: Path,
) -> Path:
    """Verify a frozen package and copy payload into an isolated writable workspace."""
    pkg = verify_package(package_dir)
    ws = workspace_dir.resolve()
    rcpt = receipt_path.resolve()
    if ws.exists():
        raise FileExistsError(f"workspace destination already exists: {ws}")
    if rcpt.exists():
        raise FileExistsError(f"workspace receipt already exists: {rcpt}")
    if rcpt.is_relative_to(ws) or rcpt.is_relative_to(pkg.root):
        raise ValueError("workspace receipt must sit outside both source package and workspace")

    shutil.copytree(pkg.payload_root, ws)
    rcpt.parent.mkdir(parents=True, exist_ok=True)
    receipt_data = {
        "schema_version": SCHEMA_VERSION,
        "workspace_root": str(ws),
        "parent_package_id": pkg.package_id,
        "parent_manifest_sha256": pkg.manifest_sha256,
        "exports": pkg.exports.to_dict(),
        "metadata": pkg.metadata,
    }
    rcpt.write_text(json.dumps(receipt_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ws


def snapshot_workspace(
    receipt_path: Path,
    destination: Path,
    *,
    package_id: str,
    exports: ContextExports | None = None,
    metadata: dict[str, Any] | None = None,
) -> KnowledgePackage:
    """Freeze a modified workspace into a new immutable ICL package with lineage SHA."""
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    ws_root = Path(raw["workspace_root"]).resolve()
    exp = exports or ContextExports.from_dict(raw.get("exports", {}))
    merged_meta = dict(raw.get("metadata", {}))
    if metadata:
        merged_meta.update(metadata)
    icl_meta = dict(merged_meta.get("icl", {}))
    icl_meta["parent_package_id"] = raw["parent_package_id"]
    icl_meta["parent_manifest_sha256"] = raw["parent_manifest_sha256"]
    merged_meta["icl"] = icl_meta
    return build_package(
        ws_root,
        destination,
        package_id=package_id,
        exports=exp,
        metadata=merged_meta,
    )


def make_icl_tools(package_dir: Path, *, name_prefix: str = "icl") -> tuple[LocalToolSpec, ...]:
    """Build @readonly Toolkit specs for safe, hash-verified ICL retrieval at runtime."""
    pkg = verify_package(package_dir)

    def _safe_resolve(rel: str) -> Path:
        norm = _validate_rel_path(rel)
        target = (pkg.payload_root / norm).resolve()
        if not target.is_relative_to(pkg.payload_root.resolve()):
            raise ValueError("path escapes ICL payload root")
        return target

    @readonly
    def list_files(args: dict[str, Any]) -> ToolResult:
        del args
        return ToolResult(
            ok=True,
            content="\n".join(sorted(pkg.files)),
            data={"files": sorted(pkg.files), "manifest_sha256": pkg.manifest_sha256},
            readonly=True,
        )

    @readonly
    def read_text(args: dict[str, Any]) -> ToolResult:
        rel = str(args.get("path", ""))
        max_chars = int(args.get("max_chars", 4000))
        target = _safe_resolve(rel)
        if not target.is_file():
            return ToolResult(ok=False, content=f"missing file: {rel}", error_code="NOT_FOUND")
        text = target.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return ToolResult(ok=True, content=text, data={"path": rel}, readonly=True)

    return (
        LocalToolSpec(
            name=f"{name_prefix}_list",
            description="List verified files in the frozen ICL knowledge package.",
            input_schema={"type": "object", "properties": {}},
            handler=list_files,
            readonly=True,
        ),
        LocalToolSpec(
            name=f"{name_prefix}_read_text",
            description="Read a UTF-8 note, recovery guide, or helper script from the ICL package.",
            input_schema={
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 4000},
                },
            },
            handler=read_text,
            readonly=True,
        ),
    )
