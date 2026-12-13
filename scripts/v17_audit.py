"""Pin the C1 cohort and verify reachable Git objects and all retained local evidence."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

from v17_episode import CONFIGS, REPO, RESULTS, ROOT, digest, fingerprint, read_json, save

FORBIDDEN = {".bin", ".safetensors", ".pt", ".pth", ".gguf", ".mp4", ".sqlite3", ".onnx"}
MAX_SIZE = 20_000_000
# Match full token shapes, never log matches or data from the credential files.
PATTERN = re.compile(
    rb"(?:\bsk-(?:proj-|svcacct-)?[\w-]{32,}|\bhf_[A-Za-z0-9]{24,}"
    rb"|\bgh[pousr]_[A-Za-z0-9_]{32,}|\bgithub_pat_[\w]{50,}"
    rb"|-----BEGIN (?:OPENSSH |EC |RSA )?PRIVATE KEY-----)"
)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)


def local_values():
    out = []
    for name in ("omlx", "openai"):
        file = Path.home() / ".config/bigsmall_harness" / (name + ".env")
        if not file.is_file():
            continue
        for line in file.read_text().splitlines():
            for word in shlex.split(line, comments=True):
                var, _, value = word.partition("=")
                if var in {"OPENAI_API_KEY", "OMLX_API_KEY", "HF_TOKEN"} and len(value) >= 8:
                    out.append(value.encode())
    return out


def scan():
    values = local_values()

    def flagged(data):
        return bool(PATTERN.search(data) or any(key in data for key in values))

    reachable = git("rev-list", "--objects", "--all", "HEAD").splitlines()
    names = [line.split(b" ", 1)[0] for line in reachable]
    raw_paths = [line.partition(b" ")[2] for line in reachable if b" " in line]
    for row in git("ls-files", "--stage", "-z").split(b"\0"):
        if row:
            fields, _, path = row.partition(b"\t")
            names.append(fields.split()[1])
            raw_paths.append(path)
    forbidden = sum(
        Path(p.decode(errors="replace")).suffix.lower() in FORBIDDEN
        or p.startswith(b"results/v17_robodojo/")
        for p in set(raw_paths)
    )
    objects = sorted(set(names))
    maximum = oversized = hits = synthetic = 0
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for name in objects:
            proc.stdin.write(name + b"\n")
            proc.stdin.flush()
            obj, _, length = proc.stdout.readline().split()
            if name != obj:
                raise ValueError("git object mismatch")
            size = int(length)
            maximum = max(size, maximum)
            oversized += int(size >= MAX_SIZE)
            data = proc.stdout.read(size)
            if len(data) != size or proc.stdout.read(1) != b"\n":
                raise ValueError("short git object")
            # Exact ancestral blob in tests/test_cloud_edge_runtime_config.py.
            # A mocked redaction test uses a synthetic, hyphenated placeholder.
            # Never exempt a match against an actual credential or a modified blob.
            if (
                name == b"342e24b45a388c1661cd790082c2d155524d732b"
                and PATTERN.search(data)
                and not any(key in data for key in values)
            ):
                synthetic += 1
            else:
                hits += int(flagged(data))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("object enumeration failed")
    logs = 0
    for f in RESULTS.rglob("*"):
        if f.is_file() and f.suffix.lower() in {
            ".json",
            ".jsonl",
            ".csv",
            ".log",
            ".txt",
            ".sqlite3",
        }:
            logs += int(flagged(f.read_bytes()))
    report = dict(
        scope="all refs plus index",
        head=git("rev-parse", "HEAD").decode().strip(),
        objects=len(objects),
        largest_object_bytes=maximum,
        objects_ge_20mb=oversized,
        forbidden_paths=forbidden,
        suspect_git_objects=hits,
        reviewed_synthetic_fixture_blobs=synthetic,
        suspect_local_logs=logs,
        passed=not (oversized or hits or forbidden or logs),
    )
    print(json.dumps(report))
    if not report["passed"]:
        raise RuntimeError("review required, values withheld")
    return report


def freeze(round_no):
    if not round_no or (RESULTS / "frozen_c1.json").exists():
        raise RuntimeError("provide selected round, cannot repin")
    if git("status", "--porcelain"):
        raise RuntimeError("dirty source tree")
    selected = RESULTS / "tuning" / f"round_{round_no}"
    source = fingerprint()
    rows = [read_json(p) for p in sorted(selected.glob("*/record.json"))]
    configs = {name: digest(p) for name, p in CONFIGS.items()}
    if len(rows) != 2 or any(
        row["source_hash"] != source
        or configs[row["method"]] != row["config_hash"]
        or row["cloud_cost_nusd"]
        or row["cloud_calls"]
        for row in rows
    ):
        raise RuntimeError("no matching free tuning pair")
    report = dict(
        frozen_c1_commit=git("rev-parse", "HEAD").decode().strip(),
        source_hash=source,
        config_hashes=configs,
        selected_round=round_no,
        runs=[r["run_id"] for r in rows],
        git_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
    )
    save(RESULTS / "frozen_c1.json", report)
    print(json.dumps(report))


def manifest():
    target = RESULTS / "FREEZE.sha256.json"
    evidence = {
        p
        for p in RESULTS.rglob("*")
        if p.is_file() and p != target and p.suffix.lower() not in {".tmp", ".lock", ".pyc"}
    }
    for p in RESULTS.rglob("attempt.json"):
        row = read_json(p)
        for name in [row.get("official_result"), *row.get("videos", [])]:
            if name:
                path = Path(name)
                if not path.resolve().is_relative_to((REPO / "eval_result").resolve()):
                    raise ValueError("unexpected evidence location")
                evidence.add(path)
    for p in RESULTS.rglob("record.json"):
        row = read_json(p)
        for filename, sha in row["evidence_sha256"].items():
            if digest(Path(filename)) != sha:
                raise ValueError("post-run evidence changed")
    files = {}
    for path in sorted(evidence):
        label = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        with path.open("rb") as stream:
            files[label] = hashlib.file_digest(stream, "sha256").hexdigest()
    counts = {
        ext: sum(k.endswith(ext) for k in files)
        for ext in (".mp4", ".csv", ".json", ".sqlite3", ".jsonl", ".jpg")
    }
    counts[".tmp.mp4"] = sum(name.endswith(".tmp.mp4") for name in files)
    counts["final_mp4"] = counts[".mp4"] - counts[".tmp.mp4"]
    save(target, dict(algorithm="sha256", counts=counts, files=files))
    print(len(files), counts, digest(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["scan", "freeze", "manifest"])
    parser.add_argument("--round", type=int, choices=range(1, 5))
    opts = parser.parse_args()
    if opts.command == "scan":
        scan()
    elif opts.command == "freeze":
        freeze(opts.round)
    else:
        manifest()
