"""Run an isolated v1.7 public-layout cell and retain all attempts and video evidence."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import yaml
from v16_robodojo_eval import digest, gpu_sample, official_episode, read_json, save

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/v17_robodojo"
REPO = Path.home() / "文档/ChatGPT/robodojo_eval/RoboDojo"
METHODS = ("M_edge_9b", "M7_cloud_gpt62", "M8_cloud_edge_router")
TASKS = ("cover_blocks", "stack_bowls", "pack_objects_into_box", "classify_objects_by_language")
CONFIGS = {m: ROOT / f"configs/agents/v17_robodojo_{m}.yaml" for m in METHODS}
ADAPTER = "bigsmall_harness_v17"


def fingerprint():
    def tree(folder):
        return {
            str(f.relative_to(folder)): digest(f)
            for f in sorted(folder.rglob("*"))
            if f.suffix in (".py", ".sh", ".yaml", ".yml")
        }

    adapter = tree(ROOT / "integrations/robodojo/xpolicy_v17")
    deployed = tree(REPO / "XPolicyLab/policy" / ADAPTER)
    if not adapter or adapter != deployed:
        raise RuntimeError("adapter drift")
    data = {"source": tree(ROOT / "src/bigsmall_harness"), "adapter": adapter}
    for repo in (REPO, REPO / "XPolicyLab"):
        subprocess.run(
            ["git", "--no-optional-locks", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=True
        )
        data[repo.name] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    for cfg in ("env_cfg/arx_x5_16gb.yml", "env_cfg/sim/sim_config_16gb.yml"):
        data[cfg] = digest(REPO / cfg)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def frames(directory, record, trace):
    videos = record["videos"]
    if len(videos) != 3:
        return []
    events = [
        b["first_frame"] + b.get("observed_steps", 0)
        for b in trace["blocks"]
        if b["kind"] in {"hover", "descend", "settle", "lift", "slide", "home", "direct"}
    ]
    indices = sorted({0, *events[:15], record["steps"]})
    columns = []
    counts = []
    for path in videos:
        video = cv2.VideoCapture(path)
        column = []
        count = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            if count in indices:
                tile = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, str(count), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(
                    tile, str(count), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                )
                column.append(tile)
            count += 1
        video.release()
        counts.append(count)
        if column:
            columns.append(np.vstack(column))
    if len(columns) == 3 and len(set(counts)) == 1:
        cv2.imwrite(str(directory / "triplets.jpg"), np.hstack(columns))
    return counts


def compare_initial_views(records):
    """Independent check on the initial encoded cameras, allowing renderer/codec noise."""
    deviations = []
    views = []
    for record in records:
        cameras = []
        if len(record["videos"]) != 3:
            raise ValueError("expected three cameras")
        for p in record["videos"]:
            reader = cv2.VideoCapture(p)
            ok, frame = reader.read()
            reader.release()
            if not ok:
                raise ValueError("missing first video frame")
            cameras.append(cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA))
        views.append(np.stack(cameras).astype(float))
    for i, current in enumerate(views):
        for j, previous in enumerate(views[:i]):
            delta = np.abs(current - previous)
            deviations.append(
                dict(
                    pair=[j, i],
                    mae=delta.mean(axis=(1, 2, 3)).tolist(),
                    p99=np.quantile(delta, 0.99, axis=(1, 2, 3)).tolist(),
                )
            )
    exact = len({row["initial_rgb_state_sha256"] for row in records}) == 1
    layout_ok = len({row["layout_hash"] for row in records}) == 1 and all(
        row["episode"].get("layout_id") is not None for row in records
    )
    return dict(
        layout_hash=records[0]["layout_hash"],
        identical_layout=layout_ok,
        identical_rgb=exact,
        initial_view_deltas=deviations,
        scene_consistent=layout_ok
        and all(max(item["mae"]) <= 3 and max(item["p99"]) <= 15 for item in deviations),
    )


def execute(directory, task, seed, method, phase="tuning"):
    if (directory / "record.json").exists():
        raise RuntimeError("refusing to overwrite a completed cell")
    cfg = yaml.safe_load(CONFIGS[method].read_text())
    paid = cfg["mode"] != "edge"
    if paid and (
        phase not in ("smoke", "formal") or os.getenv("BIGSMALL_VLM_ALLOW_PAID_CALL") != "true"
    ):
        raise RuntimeError("paid mode disabled")
    source = fingerprint()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if phase in ("smoke", "formal"):
        frozen = read_json(RESULTS / "frozen_c1.json")
        if frozen["source_hash"] != source or frozen["frozen_c1_commit"] != commit:
            raise RuntimeError("cohort drift")
    used, free = gpu_sample()
    if free < 13500:
        raise RuntimeError("insufficient free GPU memory")
    run_id = time.strftime("v17-%Y%m%dT%H%M%SZ-", time.gmtime()) + uuid.uuid4().hex[:12]
    evidence = directory / run_id
    evidence.mkdir(parents=True)
    env = dict(
        os.environ,
        ROBODOJO_RUN_ID=run_id,
        BIGSMALL_AGENT_CONFIG=str(CONFIGS[method]),
        BIGSMALL_TELEMETRY_DIR=str(evidence),
        ROBODOJO_MAX_BASH_RETRIES="1",
        BIGSMALL_HARNESS_ROOT=str(ROOT),
        BIGSMALL_V17_PHASE=phase,
        EVAL_ENV_TYPE="sim",
        BIGSMALL_POLICY_PYTHON=str(REPO.parent / ".venv-policy-server/bin/python"),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        PYTHONPATH="",
        OMNI_KIT_DISABLE_CRASH_REPORTER="1",
        OMNI_KIT_ACCEPT_EULA="YES",
        TERM="xterm-256color",
    )
    for key in ("OMLX_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"):
        env.pop(key, None)
    if not paid:
        env.pop("BIGSMALL_VLM_ALLOW_PAID_CALL", None)
    cmd = [
        "bash",
        "scripts/robodojo.sh",
        "eval",
        "--policy-dir",
        f"XPolicyLab/policy/{ADAPTER}",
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
    record = dict(
        run_id=run_id,
        task=task,
        seed=seed,
        method=method,
        phase=phase,
        config_hash=digest(CONFIGS[method]),
        source_hash=source,
        commit=commit,
        argv=cmd,
        gpu_baseline_free_mib=free,
        telemetry_dir=str(evidence),
    )
    save(evidence / "start.json", record)
    start = time.monotonic()
    peak = used
    print(run_id, task, seed, method, flush=True)
    with (evidence / "eval.log").open("w") as log, (evidence / "gpu.csv").open("w") as samples:
        writer = csv.writer(samples)
        writer.writerow(["elapsed_s", "used_mib", "free_mib"])
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env) as proc:
            save(evidence / "pid.json", dict(pid=proc.pid))
            while proc.poll() is None:
                used, free = gpu_sample()
                peak = max(peak, used)
                writer.writerow([round(time.monotonic() - start, 2), used, free])
                samples.flush()
                time.sleep(1)
    out = (
        REPO
        / "eval_result/RoboDojo"
        / task
        / ADAPTER
        / "arx_x5_16gb"
        / (f"{seed}_ckpt_name={method},action_type=ee")
        / run_id
    )
    result = out / "_result.json"
    episode = official_episode(read_json(result)) if result.is_file() else None
    plain = re.sub(r"\x1b\[[0-9;]*m", "", (evidence / "eval.log").read_text(errors="replace"))
    steps = [int(v) for v in re.findall(r"env0 step:\s*(\d+)\s*/", plain)]
    record.update(
        exit_code=proc.returncode,
        elapsed_s=round(time.monotonic() - start, 2),
        gpu_peak_used_mib=peak,
        episode=episode,
        steps=max(steps, default=0),
        official_result=str(result) if episode else None,
        videos=[str(p) for p in sorted(out.glob("*.mp4"))],
        telemetry=[str(p) for p in sorted(evidence.glob("episode-*.json"))],
    )
    save(evidence / "attempt.json", record)
    if not episode or len(record["telemetry"]) != 1:
        raise RuntimeError(f"incomplete attempt {run_id}")
    trace = read_json(Path(record["telemetry"][0]))
    ik = read_json(evidence / "client_ik.json")
    if (evidence / "solver-status.json").exists():
        from bigsmall_harness.integrations.robodojo.middleware_bridge import (
            ZeroGTVisualEffectVerifier,
        )

        accepted = read_json(evidence / "solver-status.json")
        if len(accepted) != record["steps"] * 2 or accepted.count(False) != ik["ik_rejections"]:
            raise RuntimeError("missing solver frames")
        blocks = []
        for block in trace["blocks"]:
            if block.get("observed_steps"):
                i = block["first_frame"]
                j = i + block["observed_steps"]
                blocks.append(
                    dict(
                        begin=i,
                        end=j,
                        kind=block["kind"],
                        **ZeroGTVisualEffectVerifier.audit_ik(accepted, i, j),
                    )
                )
        save(evidence / "offline-ik.json", blocks)
    record.update(
        video_frames=frames(directory, record, trace),
        **ik,
        ik_rate=ik["ik_rejections"] / max(1, ik["ik_calls"]),
        instruction_sha256=trace["instruction_sha256"],
        initial_rgb_state_sha256=trace["initial_rgb_state_sha256"],
        layout_hash=hashlib.sha256(
            json.dumps(
                [
                    task,
                    seed,
                    episode.get("layout_id"),
                    trace["instruction_sha256"],
                    trace["initial_state"],
                ]
            ).encode()
        ).hexdigest(),
    )
    record.update(
        {
            k: trace[k]
            for k in (
                "cloud_cost_nusd",
                "cloud_calls",
                "vlm_calls",
                "parse_errors",
                "transport_errors",
                "geometry_errors",
                "prompt_tokens",
                "completion_tokens",
                "verified_subgoals",
                "g3_interventions",
                "g4_recoveries",
                "g4_duplicate_blocks",
                "safety_blocks",
                "safety_clips",
            )
        }
    )
    record["evidence_sha256"] = {
        str(p): digest(p)
        for p in [
            result,
            *map(Path, record["videos"]),
            *map(Path, record["telemetry"]),
            evidence / "client_ik.json",
            evidence / "routing_trace.jsonl",
        ]
        if p.is_file()
    }
    save(directory / "record.json", record)
    print(
        record["steps"],
        episode["score"],
        record["ik_rate"],
        record["parse_errors"],
        record["transport_errors"],
        record["cloud_cost_nusd"],
        flush=True,
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=range(1, 5))
    args = parser.parse_args()
    folder = RESULTS / "tuning" / f"round_{args.round}"
    for name in ("stack_bowls", "cover_blocks"):
        directory = folder / name
        if not (directory / "record.json").exists():
            execute(directory, name, 0, METHODS[0])
