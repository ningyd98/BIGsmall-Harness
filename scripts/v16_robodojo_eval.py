"""Run one-environment RoboDojo experiments with fixed denominators and paired seeds."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).absolute().parents[1]
RESULTS = ROOT / "results/v16_robodojo"
CONFIGS = {
    "full": ROOT / "configs/agents/v16_robodojo_bigsmall_full.yaml",
    "raw": ROOT / "configs/agents/v16_robodojo_raw_vlm.yaml",
}
TASKS = {
    "stack_bowls": "Generalization",
    "pack_objects_into_box": "Generalization",
    "cover_blocks": "Memory",
    "align_blocks": "Precision",
    "organize_table": "Long-Horizon",
    "classify_objects_by_language": "Open-Vocabulary",
}
PAIRED = ("stack_bowls", "organize_table", "classify_objects_by_language")


def schedule(stage):
    if stage == "smoke":
        return [("stack_bowls", 0, "full")]
    if stage == "precision":
        return [("insert_tubes", seed, "full") for seed in range(2)]
    if stage == "tier1":
        return [(task, seed, "full") for seed in range(2) for task in TASKS]
    if stage == "tier2":
        return [(t, s, m) for s in range(3) for t in PAIRED for m in ("full", "raw")]
    raise ValueError(stage)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


MODEL = "Qwen3.5-9B-MLX-4bit"
FLAGS = ("enable_gate", "enable_recovery", "enable_safety_shield", "enable_context_compression")
STAGES = dict(
    smoke="smoke", tier1="tier1_5dim", precision="tier1_precision", tier2="tier2_ablation"
)


def configurations():
    for method, path in CONFIGS.items():
        data = yaml.safe_load(path.read_text())
        if (
            set(data) != {"model", *FLAGS}
            or data["model"] != MODEL
            or any(data[key] is not (method == "full") for key in FLAGS)
        ):
            raise ValueError(f"Unexpected ablation config: {method}")
    return {method: digest(path) for method, path in CONFIGS.items()}


def fingerprint(repo):
    files = {}
    local = ROOT / "integrations/robodojo/xpolicy"
    deployed = repo / "XPolicyLab/policy/bigsmall_harness"
    for label, directory in (
        ("src", ROOT / "src/bigsmall_harness"),
        ("adapter", local),
        ("deployed", deployed),
    ):
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".sh", ".yml", ".yaml"}:
                files[f"{label}/{path.relative_to(directory)}"] = digest(path)

    def subset(prefix):
        return {k.split("/", 1)[1]: v for k, v in files.items() if k.startswith(prefix + "/")}

    if not subset("adapter") or subset("adapter") != subset("deployed"):
        raise ValueError("Deployed adapter differs from audited source")
    for rel in ("env_cfg/arx_x5_16gb.yml", "env_cfg/sim/sim_config_16gb.yml"):
        files[rel] = digest(repo / rel)
    for project in (repo, repo / "XPolicyLab"):
        files[project.name] = subprocess.check_output(
            ["git", "-C", project, "rev-parse", "HEAD"], text=True
        ).strip()
        subprocess.run(["git", "-C", project, "diff", "--quiet", "HEAD", "--"], check=True)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def cohort(repo):
    # Smoke can run on a staged candidate. Never admit unstaged source edits.
    subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "--"], check=True)
    return dict(
        model=MODEL,
        enable_thinking=False,
        source_hash=fingerprint(repo),
        config_hashes=configurations(),
        tree=subprocess.check_output(["git", "-C", ROOT, "write-tree"], text=True).strip(),
        commit=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
    )


def verify_smoke_cohort(candidate, frozen):
    """Require the exact candidate tree, either already committed or committed after smoke."""
    tree, *parents = subprocess.check_output(
        ["git", "-C", ROOT, "show", "-s", "--format=%T %P", frozen["commit"]], text=True
    ).split()
    if (
        frozen["tree"] != tree
        or candidate != {**frozen, "commit": candidate["commit"]}
        or (candidate["commit"] != frozen["commit"] and parents != [candidate["commit"]])
    ):
        raise RuntimeError("Smoke differs from formal cohort")


def verify_record(record, cell, frozen):
    task, seed, method = cell
    expected = dict(
        task=task,
        seed=seed,
        method=method,
        model=MODEL,
        source_hash=frozen["source_hash"],
        config_hash=frozen["config_hashes"][method],
        commit=frozen["commit"],
    )
    if (
        any(record.get(k) != v for k, v in expected.items())
        or record.get("enable_thinking") is not False
    ):
        raise ValueError(f"Record identity mismatch: {cell}")
    result = Path(record["official_result"])
    if (
        result.parent.name != record["run_id"]
        or digest(result) != record["official_sha256"]
        or official_episode(read_json(result)) != record["episode"]
    ):
        raise ValueError(f"Official result mismatch: {cell}")
    if len(record["telemetry"]) != 1 or len(record["videos"]) != 3:
        raise ValueError("Incomplete episode evidence")
    evidence = Path(record["telemetry_dir"])
    trace_path = Path(record["telemetry"][0])
    paths = [
        trace_path,
        evidence / "client_ik.json",
        Path(record["log"]).with_name("gpu.csv"),
        *map(Path, record["videos"]),
    ]
    if (
        evidence.name != record["run_id"]
        or trace_path.parent != evidence
        or any(path.parent != result.parent for path in paths[3:])
        or {str(path): digest(path) for path in paths} != record["evidence_sha256"]
    ):
        raise ValueError("Evidence mismatch")
    trace = read_json(trace_path)
    if (
        trace.get("model") != MODEL
        or trace.get("enable_thinking") is not False
        or any(trace.get(key) is not (method == "full") for key in FLAGS)
        or trace.get("cloud_cost_usd") != 0
        or not trace.get("instruction_sha256")
        or len(trace["inferences"]) != trace["vlm_calls"]
        or sum(c["error"] == "transport" for c in trace["inferences"]) != trace["transport_errors"]
        or trace["transport_errors"] != trace["inference_errors"]
    ):
        raise ValueError("Invalid policy evidence")
    return trace


def smoke_gate(record, trace):
    latencies = [c["latency_ms"] for c in trace["inferences"]]
    if (
        record["exit_code"]
        or record["episode"].get("error")
        or trace["status"] != "ended"
        or not trace["vlm_calls"]
        or not trace["images_sent_count"]
        or trace["transport_errors"]
        or trace["parse_errors"]
        or trace["cloud_cost_usd"] != 0
        or not math.isfinite(record["elapsed_s"])
        or not latencies
        or not all(math.isfinite(x) and x > 0 for x in latencies)
        or sum(latencies) / len(latencies) > 6500
    ):
        raise RuntimeError("Smoke telemetry gate failed")


def official_episode(data):
    details = list(data.get("details", {}).values())
    if data.get("eval_time") != 1 or len(details) != 1:
        raise ValueError("Expected exactly one official episode")
    detail = details[0]
    if not isinstance(detail["success"], bool) or not 0 <= detail["score"] <= 1:
        raise ValueError("Invalid official episode")
    return detail


def gpu_sample():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    return [int(number) for number in out.strip().split(",")]


def read_json(path):
    return json.loads(path.read_text())


def execute(repo, directory, task, seed, method, frozen):
    directory.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("v16-%Y%m%dT%H%M%SZ-", time.gmtime()) + uuid.uuid4().hex[:12]
    evidence = directory / run_id
    evidence.mkdir()
    logs = repo.parent / "logs/v16" / run_id
    logs.mkdir(parents=True)
    used, free = gpu_sample()
    if free < 13500:
        raise RuntimeError(f"GPU 0 free {free} MiB, required 13,500 MiB")
    env = dict(
        os.environ,
        ROBODOJO_RUN_ID=run_id,
        BIGSMALL_AGENT_CONFIG=str(CONFIGS[method]),
        BIGSMALL_TELEMETRY_DIR=str(evidence),
        BIGSMALL_PROBE_MODE="false",
        ROBODOJO_MAX_BASH_RETRIES="1",
        BIGSMALL_HARNESS_ROOT=str(ROOT),
        BIGSMALL_POLICY_PYTHON=str(repo.parent / ".venv-policy-server/bin/python"),
        no_proxy="127.0.0.1,localhost",
        NO_PROXY="127.0.0.1,localhost",
        OMNI_KIT_DISABLE_CRASH_REPORTER="1",
        OMNI_KIT_ACCEPT_EULA="YES",
        TERM="xterm-256color",
    )
    env.pop("BIGSMALL_VLM_ALLOW_PAID_CALL", None)
    env.pop("OMLX_API_KEY", None)  # Only the isolated policy launcher sources the credential.
    cmd = [
        "bash",
        "scripts/robodojo.sh",
        "eval",
        "--policy-dir",
        "XPolicyLab/policy/bigsmall_harness",
        "--task",
        task,
        "--ckpt",
        method,
        "--env-cfg",
        "arx_x5_16gb",
        "--action-type",
        "ee",
        "--seed",
        str(seed),
        "--eval-num",
        "1",
        "--policy-env",
        "RoboDojo",
        "--eval-env",
        "RoboDojo",
    ]
    record = {
        "task": task,
        "dimension": "Precision" if task == "insert_tubes" else TASKS[task],
        "seed": seed,
        "method": method,
        "run_id": run_id,
        "source_hash": frozen["source_hash"],
        "commit": frozen["commit"],
        "model": MODEL,
        "enable_thinking": False,
        "config_hash": frozen["config_hashes"][method],
        "argv": cmd,
        "log": str(logs / "eval.log"),
        "telemetry_dir": str(evidence),
        "gpu_baseline_used_mib": used,
        "gpu_baseline_free_mib": free,
    }
    save(evidence / "start.json", record)
    start = time.monotonic()
    peak = used
    with (logs / "eval.log").open("w") as log, (logs / "gpu.csv").open("w") as samples:
        writer = csv.writer(samples)
        writer.writerow(["elapsed_s", "used_mib", "free_mib"])
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=repo, env=env) as proc:
            while proc.poll() is None:
                used, free = gpu_sample()
                peak = max(peak, used)
                writer.writerow([round(time.monotonic() - start, 2), used, free])
                samples.flush()
                time.sleep(1)
    elapsed = time.monotonic() - start
    out = (
        repo
        / "eval_result/RoboDojo"
        / task
        / "bigsmall_harness/arx_x5_16gb"
        / f"{seed}_ckpt_name={method},action_type=ee"
        / run_id
    )
    result = out / "_result.json"
    episode = official_episode(read_json(result)) if result.is_file() else None
    plain = re.sub(r"\x1b\[[0-9;]*m", "", (logs / "eval.log").read_text(errors="replace"))
    steps = [int(v) for v in re.findall(r"env0 step:\s*(\d+)\s*/", plain)]
    record.update(
        exit_code=proc.returncode,
        elapsed_s=round(elapsed, 2),
        gpu_peak_used_mib=peak,
        episode=episode,
        steps=max(steps, default=0),
        official_result=str(result) if episode else None,
        official_sha256=digest(result) if episode else None,
        videos=[str(p) for p in sorted(out.glob("*.mp4"))],
        telemetry=[str(p) for p in sorted(evidence.glob("episode-*.json"))],
    )
    save(evidence / "attempt.json", record)
    if episode is None:
        raise RuntimeError(f"Run ended before official scoring; retained {evidence}")
    paths = [
        *map(Path, record["telemetry"]),
        evidence / "client_ik.json",
        logs / "gpu.csv",
        *map(Path, record["videos"]),
    ]
    record["evidence_sha256"] = {str(path): digest(path) for path in paths if path.is_file()}
    save(directory / "record.json", record)
    return record


def official_summary(repo, tier_dir, cells):
    """Expose the selected Tier 1 runs to the unmodified upstream summarizer."""
    original = repo / "eval_result/RoboDojo"
    output = (tier_dir / "official").absolute()
    for task, seed, method in cells:
        record = read_json(tier_dir / task / f"seed-{seed}" / method / "record.json")
        run = Path(record["official_result"]).parent
        link = output / run.relative_to(original)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() and link.readlink() == run:
            continue
        link.symlink_to(run, target_is_directory=True)
    with (output / "summarize.log").open("w") as log:
        subprocess.run(
            ["bash", "scripts/robodojo.sh", "summarize"],
            cwd=repo,
            env=dict(os.environ, ROBODOJO_EVAL_ROOT=str(output)),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "tier1", "precision", "tier2"])
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    frozen = cohort(args.repo)
    stage_dir = RESULTS / STAGES[args.stage]
    lock = (stage_dir if args.stage == "smoke" else RESULTS) / "cohort.json"
    if lock.exists():
        if read_json(lock) != frozen:
            raise RuntimeError("Frozen cohort changed")
    else:
        if args.stage not in {"smoke", "tier1"}:
            raise RuntimeError("Missing formal cohort")
        if args.stage == "tier1":
            smoke = RESULTS / STAGES["smoke"]
            candidate = read_json(smoke / "cohort.json")
            verify_smoke_cohort(candidate, frozen)
            cell = schedule("smoke")[0]
            record = read_json(smoke / cell[0] / "seed-0/full/record.json")
            smoke_gate(record, verify_record(record, cell, candidate))
            review = read_json(smoke / "visual-review.json")
            if review["run_id"] != record["run_id"] or review["grasp_attempt"] is not True:
                raise RuntimeError("Missing visual confirmation")
        save(lock, frozen)
    cells = schedule(args.stage)
    plan = stage_dir / "schedule.json"
    if plan.exists() and list(map(tuple, read_json(plan))) != cells:
        raise RuntimeError("Schedule changed")
    save(plan, cells)
    for task, seed, method in cells:
        if cohort(args.repo) != frozen:
            raise RuntimeError("Cohort changed during evaluation")
        directory = stage_dir / task / f"seed-{seed}" / method
        path = directory / "record.json"
        origin = RESULTS / STAGES["tier1"] / task / f"seed-{seed}" / method / "record.json"
        reuse = args.stage == "tier2" and method == "full" and seed in (0, 1)
        if path.exists():
            record = read_json(path)
        elif reuse:
            record = {**read_json(origin), "reused_from": str(origin)}
            verify_record(record, (task, seed, method), frozen)
            save(path, record)
        else:
            for start in directory.glob("*/start.json"):
                prior = read_json(start)
                if (
                    read_json(start.with_name("attempt.json")).get("episode") is not None
                    if start.with_name("attempt.json").exists()
                    else True
                ):
                    raise RuntimeError(f"Reconcile interrupted run before retry: {prior['run_id']}")
            record = execute(args.repo, directory, task, seed, method, frozen)
        if reuse and record != {**read_json(origin), "reused_from": str(origin)}:
            raise RuntimeError("Invalid reuse")
        trace = verify_record(record, (task, seed, method), frozen)
        if cohort(args.repo) != frozen:
            raise RuntimeError("Cohort changed during episode")
        print(task, seed, method, record["episode"], flush=True)
        if args.stage == "smoke":
            smoke_gate(record, trace)
        if args.stage == "tier2" and method == "raw":
            full = read_json(directory.parent / "full/record.json")
            other = verify_record(full, (task, seed, "full"), frozen)
            if (
                other["instruction_sha256"] != trace["instruction_sha256"]
                or full["episode"]["layout_id"] != record["episode"]["layout_id"]
            ):
                raise RuntimeError("Unmatched pair")

    if args.stage in {"tier1", "precision"}:
        official_summary(args.repo, stage_dir, cells)


if __name__ == "__main__":
    main()
