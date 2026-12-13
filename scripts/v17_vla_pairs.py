"""Public RoboDojo X5 layouts, seed-matched X-VLA trials. No cloud credentials."""

import argparse
import os

from v17_episode import (
    CONFIGS,
    RESULTS,
    ROOT,
    TASKS,
    compare_initial_views,
    digest,
    execute,
    fingerprint,
    read_json,
    save,
)
from v17_matrix import csv_out, metrics
from v17_xvla_download import DEST, WEIGHTS_SHA

BASE = RESULTS / "c2_vla"
VARIANTS = ("Raw_VLA", "Hybrid_VLA_BIGsmall")


def preflight(seed):
    selection = read_json(BASE / "preflight_audit.json")["selection"]
    if not selection["admissible"] or selection["vla_peak_mib"] > 6000:
        raise RuntimeError("coexistence gate has not passed")
    import hashlib

    with (DEST / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA:
            raise RuntimeError("checkpoint changed")
    for variant in VARIANTS:
        CONFIGS[variant] = ROOT / f"configs/agents/v17_robodojo_{variant}.yaml"
    cohort = dict(
        source_hash=fingerprint(),
        worker=digest(ROOT / "scripts/v17_xvla_worker.py"),
        digest=WEIGHTS_SHA,
        config={m: digest(CONFIGS[m]) for m in VARIANTS},
        methods=list(VARIANTS),
        tasks=list(TASKS[:3]),
        seeds=[0],
    )
    path = BASE / "cohort.json"
    if seed == 1:
        # Keep the original selection and first three pairs immutable.
        if read_json(path) != cohort or not all(
            (BASE / "paired" / t / "seed-0/matched.json").is_file() for t in cohort["tasks"]
        ):
            raise RuntimeError("seed 0 must be complete with the same inference policy")
        path = BASE / "cohort-seed1.json"
        cohort["seeds"] = [seed]
    if path.exists() and read_json(path) != cohort:
        raise RuntimeError("mixed cohort")
    save(path, cohort)


def export_cells():
    rows = []
    for path in sorted(BASE.glob("paired/*/seed-*/*/*/start.json")):
        start = read_json(path)
        marker = path.parents[2] / "matched.json"
        record = path.parents[1] / "record.json"
        if record.exists() and read_json(record)["run_id"] == start["run_id"]:
            r = read_json(record)
            t = read_json(record.parent / r["run_id"] / os.path.basename(r["telemetry"][0]))
            data = metrics(r)
            data.update(
                {
                    k: t[k]
                    for k in (
                        "vla_calls",
                        "vla_rejections",
                        "backend_committed",
                        "stall_events",
                        "recovered_stalls",
                        "bimanual_violations",
                        "reprompts",
                    )
                }
            )
            data.update(
                vla_ms=sum(t["vla_latency_ms"]) / max(1, t["vla_calls"]),
                stage_changes=sum(b["trigger"] == "transition" for b in t["blocks"]),
            )
        else:
            data = {k: start[k] for k in ("task", "method", "seed", "run_id")}
            data.update(score=0, success=0, error=True, cloud_cost_nusd=0)
            save(path.parent / "interruption.json", data)
        data.update(matched=marker.is_file() and start["run_id"] in read_json(marker)["runs"])
        rows.append(data)
    csv_out(BASE / "paired-vla-results.csv", rows, ["task", "method", "seed", "score", "success"])


def run(seed):
    for key in ("BIGSMALL_VLM_ALLOW_PAID_CALL", "OPENAI_API_KEY", "HF_TOKEN"):
        os.environ.pop(key, None)
    preflight(seed)
    for task in TASKS[:3]:
        group = BASE / "paired" / task / f"seed-{seed}"
        rows = []
        for method in VARIANTS:
            path = group / method
            try:
                if (path / "record.json").exists():
                    row = read_json(path / "record.json")
                else:
                    row = execute(path, task, seed, method, "c2")
                if (
                    row["cloud_calls"]
                    or row["cloud_cost_nusd"]
                    or row["exit_code"]
                    or row["video_frames"] != [row["steps"] + 1] * 3
                    or row["source_hash"] != fingerprint()
                ):
                    raise RuntimeError("C2 cell integrity failure")
                rows.append(row)
            finally:
                export_cells()
        match = compare_initial_views(rows)
        if not match["scene_consistent"]:
            save(group / "mismatch.json", match)
            raise RuntimeError("unmatched C2 layout or scene")
        save(
            group / "matched.json",
            dict(task=task, seed=seed, runs=[r["run_id"] for r in rows], **match),
        )
        export_cells()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    run(parser.parse_args().seed)
