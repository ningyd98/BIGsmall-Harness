"""Fetch only the pinned X5 EE policy and processor. Never load repository Python or pickle."""

import hashlib
import shutil
import time
from pathlib import Path

import httpx
from v17_episode import REPO, RESULTS, read_json, save

MODEL = "Hazel500am/X-VLA-GeoRefiner-RoboDojo"
REV = "7d4f51b57c4b7ca2c1aa80a72143264e49b29063"
PREFIX = "xvla/RoboDojo-sim-arx_x5-ee-0/ckpt-100000/"
WEIGHTS_SHA = "c3792e85cbfb98bf6f8b175ad517b7c08486f3849597f74b2b270a8520568f55"
C2 = RESULTS / "c2_vla"
DEST = REPO.parent / "vla_venvs/xvla-v17/checkpoint"


def fetch(client, spec):
    ref = spec["rfilename"]
    size = spec["size"]
    target = DEST / Path(ref).name
    tmp = target.with_suffix(target.suffix + ".part")
    is_lfs = "lfs" in spec
    for attempt in range(5):
        if target.exists() or (tmp.exists() and tmp.stat().st_size == size):
            break
        offset = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with client.stream(
                "GET", f"https://huggingface.co/{MODEL}/resolve/{REV}/{ref}", headers=headers
            ) as response:
                if response.status_code not in (200, 206):
                    print(target.name, "HTTP", response.status_code, flush=True)
                    if response.status_code in (401, 403, 404):
                        raise RuntimeError("unavailable public model")
                    time.sleep(2**attempt)
                    continue
                if offset and (
                    response.status_code != 206
                    or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                ):
                    raise RuntimeError("download cannot safely resume")
                with tmp.open("ab") as stream:
                    for chunk in response.iter_bytes(1024**2):
                        if stream.tell() + len(chunk) > size:
                            raise RuntimeError("unexpected response length")
                        stream.write(chunk)
        except httpx.HTTPError as exc:
            print(target.name, type(exc).__name__, flush=True)
            time.sleep(2**attempt)
    path = target if target.exists() else tmp
    if not path.exists() or path.stat().st_size != size:
        raise RuntimeError("incomplete transfer retained")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if is_lfs:
        if sha != spec["lfs"]["sha256"] or sha != WEIGHTS_SHA:
            raise RuntimeError("weight checksum mismatch")
    else:
        git = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
        if git != spec["blobId"]:
            raise RuntimeError("configuration checksum mismatch")
    if path == tmp:
        tmp.replace(target)
    print(target.name, size, "verified", flush=True)
    return sha


def main():
    path = C2 / "preflight_audit.json"
    audit = read_json(path)
    entry = next(x for x in audit["candidates"] if x.get("repo") == MODEL)
    if not entry["public"] or entry["sha"] != REV:
        raise RuntimeError("unverified public revision")
    with httpx.Client(timeout=90, follow_redirects=True) as http:
        listing = http.get(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true")
        listing.raise_for_status()
        specs = [
            s
            for s in listing.json()["siblings"]
            if s["rfilename"].startswith(PREFIX)
            and s["rfilename"].endswith((".json", ".safetensors"))
        ]
        specs.sort(key=lambda x: x["size"])
        size = sum(s["size"] for s in specs)
        free = shutil.disk_usage("/").free
        if not specs or free - size < 25 * 10**9 or specs[-1]["lfs"]["sha256"] != WEIGHTS_SHA:
            raise RuntimeError("disk or pinned checkpoint gate")
        audit["selection"] = dict(
            model=MODEL,
            revision=REV,
            prefix=PREFIX,
            action_type="ee",
            adapter="X_VLA",
            required_bytes=size,
            free_bytes=free,
            post_download_bytes=free - size,
            weight_bytes=specs[-1]["size"],
            disk_ok=True,
            peak_test_required=True,
        )
        save(path, audit)
        DEST.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for spec in specs:
            hashes[spec["rfilename"]] = fetch(http, spec)
            save(
                C2 / "download.json",
                dict(
                    sha256=hashes,
                    verified_files=len(hashes),
                    verified_all=len(hashes) == len(specs),
                ),
            )


if __name__ == "__main__":
    main()
