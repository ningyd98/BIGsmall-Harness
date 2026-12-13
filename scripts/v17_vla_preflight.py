"""Anonymous, metadata-only Hub audit. Writes no weights and imports no model code."""

import argparse
import re
import shutil
from pathlib import Path

import httpx
from v17_episode import REPO, RESULTS, save

PINNED = {
    "Motubrain/MotuBrain2.0-Robodojo": "26c53046384721b21ef2b6d39b47b339cbc4bba8",
    "hqfang/MolmoAct2-RoboDojo": "68964756dbfe5b455e6b4e4aa571199aa17d087c",
}
EXTRA = {
    "GensPI/Motubrain2.0-RoboDojo": "MotuBrain2_0",
    "D-eon/a1-robodojo-joint-delta": "A1",
    "hxma/internvla_a15_robodojo_60k": "InternVLA_A1_5",
    "Hazel500am/X-VLA-GeoRefiner-RoboDojo": "X_VLA",
    "yinchenghust/SimpleMemVLA-RoboDojo-Sim": "SimpleMemVLA",
    "OpenWAM/OpenWAM-Alpha-Sim-RoboDojo": "OpenWAM",
    "Auwomo/Awomo-0.5-Robodojo": "Awomo05",
    "LiAuto-Foundation-Model/ME-U0-RoboDojo": "MachEmbodied-U0",
    "MeituanRobotics/Meituan-Robotics-0-RoboDojo": "Meituan_Robotics_0",
    "x-square-robot/wall-oss-1.0-lite-robodojo": "WallX",
}


def discover(policy):
    references = {}
    for directory in sorted(policy.iterdir()):
        if not (directory / "deploy.yml").is_file():
            continue
        ids = set()
        for path in (
            *directory.glob("download_checkpoint*"),
            directory / "README.md",
            directory / "deploy.yml",
        ):
            if not path.is_file():
                continue
            text = path.read_text(errors="ignore")
            ids.update(re.findall(r"\b[\w.-]+/[\w.-]*robodojo[\w.-]*", text, flags=re.I))
        references[directory.name] = sorted(
            x.rstrip(".")
            for x in ids
            if not x.lower().startswith(("scripts/", "config/", "datasets/", "data/", "path/"))
            and "robodojo" != x.split("/")[1].lower()
        )
    return references


def inspect(http, model, rev):
    path = f"/api/models/{model}" + (f"/revision/{rev}" if rev else "")
    row = {
        "requested": model,
        "requested_revision": rev,
        "vla_peak_mib": None,
        "weight_download_bytes": 0,
    }
    try:
        response = http.get(path, params={"blobs": "true"})
        row["http"] = response.status_code
        row["redirect_statuses"] = [r.status_code for r in response.history]
        if not response.is_success:
            return row
        meta = response.json()
        weights = {
            s["rfilename"]: s.get("size")
            for s in meta["siblings"]
            if s["rfilename"].endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl"))
        }
        sf = {k: v for k, v in weights.items() if k.endswith(".safetensors")}
        total = sum(sf.values()) if sf and None not in sf.values() else None
        row.update(
            repo=meta["id"],
            sha=meta["sha"],
            public=not (meta["gated"] or meta["private"]),
            safetensors_bytes=total,
            weights=weights,
            parameters=meta.get("safetensors"),
            safetensors_disk_ok=shutil.disk_usage("/").free - total >= 25 * 10**9
            if total
            else None,
            stored_mib=round(total / 2**20, 2) if total else None,
            largest_files=sorted(
                [(s.get("size", 0), s["rfilename"]) for s in meta["siblings"]], reverse=True
            )[:3],
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["error"] = type(exc).__name__
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=RESULTS / "c2_vla/preflight_audit.json")
    args = parser.parse_args()
    references = discover(REPO / "XPolicyLab/policy")
    audit = dict(
        free_bytes=shutil.disk_usage("/").free,
        min_post_download=25 * 10**9,
        gpu_mib=16376,
        isaac_peak_mib=[7732, 8900],
        max_vla_peak_mib=6000,
        cloud_cost_nusd=0,
        adapters=references,
        candidates=[],
    )
    candidates = {**dict.fromkeys(PINNED), **EXTRA}
    candidates.update(
        {
            "Motubrain/MotuBrain2.0-Robodojo": "MotuBrain2_0",
            "hqfang/MolmoAct2-RoboDojo": "MolmoAct2",
        }
    )
    with httpx.Client(base_url="https://huggingface.co", follow_redirects=True, timeout=20) as http:
        listing = http.get("/api/models", params={"search": "robodojo", "limit": 1000})
        listing.raise_for_status()
        public = {x["id"].lower(): x["id"] for x in listing.json()}
        audit["search_hits"] = list(public.values())
        for folder, ids in references.items():
            for name in ids:
                if name.lower() in public:
                    candidates[public[name.lower()]] = folder
        for name, adapter in candidates.items():
            row = inspect(http, name, PINNED.get(name))
            row["adapter"] = adapter
            if name in PINNED:
                row["default_ref"] = inspect(http, name, None)
                row["action_type"] = "joint"
                row["install"] = (
                    "Python 3.11 + DA3, VAE and T5Gemma"
                    if adapter == "MotuBrain2_0"
                    else "Python 3.11 + torch, transformers 5.14.1, torchvision 0.24.0"
                )
            audit["candidates"].append(row)
            save(args.output, audit)
            print(
                name,
                row.get("http"),
                row.get("safetensors_bytes"),
                (row.get("parameters") or {}).get("total"),
                row.get("largest_files", [])[:1],
                flush=True,
            )


if __name__ == "__main__":
    main()
