"""Measure the standalone CUDA peak before admitting any simulator co-residency."""

import os
import subprocess
import time

from v17_episode import REPO, RESULTS, ROOT, gpu_sample, read_json, save
from v17_xvla_download import DEST, PREFIX, WEIGHTS_SHA


def gate():
    out = RESULTS / "c2_vla"
    meta = read_json(out / "preflight_audit.json")
    downloaded = read_json(out / "download.json")
    if not (
        meta["selection"]["disk_ok"]
        and downloaded["verified_all"]
        and downloaded["sha256"][PREFIX + "model.safetensors"] == WEIGHTS_SHA
    ):
        raise RuntimeError("download verification required")
    baseline, free = gpu_sample()
    if free < 13500:
        raise RuntimeError("simulator must be offline")
    folder = out / f"cuda-{time.time_ns()}"
    folder.mkdir()
    probe = folder / "dummy.json"
    cmd = [
        DEST.parent / "bin/python",
        ROOT / "scripts/v17_xvla_worker.py",
        "--checkpoint",
        DEST,
        "--probe",
        probe,
    ]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO),
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for k in ("OMLX_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "BIGSMALL_VLM_ALLOW_PAID_CALL"):
        env.pop(k, None)
    with (
        (folder / "worker.log").open("w") as log,
        subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT) as proc,
    ):
        samples = []
        start = time.monotonic()
        while proc.poll() is None:
            used, available = gpu_sample()
            samples.append([round(time.monotonic() - start, 4), used, available])
            if available < 8000 or time.monotonic() - start > 240:
                proc.terminate()
                proc.wait(timeout=30)
                break
            time.sleep(0.08)
    save(folder / "gpu.json", samples)
    result = read_json(probe) if probe.is_file() else {}
    peak = max(
        max((s[1] - baseline for s in samples), default=0),
        result.get("after_inference_mib", 0),
        result.get("after_load_mib", 0),
    )
    ok = (
        proc.returncode == 0
        and bool(result)
        and 0 < peak <= 6000
        and peak + 8900 <= 15000
        and meta["gpu_mib"] - peak - 8900 >= 1300
    )
    report = dict(
        exit_code=proc.returncode,
        baseline_used_mib=baseline,
        standalone_peak_mib=peak,
        admissible=ok,
        probe_dir=str(folder),
        pid=proc.pid,
        dummy=result,
    )
    meta.setdefault("attempts", []).append(report)
    meta["selection"].update(vla_peak_mib=peak if result else None, admissible=ok)
    save(out / "preflight_audit.json", meta)
    print(report)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if gate() else 1)
