#!/usr/bin/env python3
"""Local SmolVLA-LIBERO HTTP service on 18766 (zero cloud, official LeRobot 0.4.4 processors)."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("SMOLVLA_MODEL_DIR", ROOT / ".envs/vla/models/smolvla_libero"))
BASE_VLM = Path(
    os.environ.get(
        "SMOLVLA_BASE_VLM",
        ROOT / ".envs/vla/models/SmolVLM2-500M-Video-Instruct",
    )
)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.processor import PolicyProcessorPipeline  # noqa: E402

app = FastAPI(title="SmolVLA-LIBERO")
policy: SmolVLAPolicy | None = None
pre: PolicyProcessorPipeline | None = None
post: PolicyProcessorPipeline | None = None
started = 0.0


class PredictRequest(BaseModel):
    images: list[str]
    state: list[float]
    task: str
    n_steps: int = 10


def _load() -> None:
    global policy, pre, post, started
    if policy is not None:
        return
    policy = SmolVLAPolicy.from_pretrained(str(MODEL_DIR), local_files_only=True)
    pre = PolicyProcessorPipeline.from_pretrained(
        str(MODEL_DIR),
        "policy_preprocessor.json",
        local_files_only=True,
        overrides={"tokenizer_processor": {"tokenizer_name": str(BASE_VLM)}},
    )
    post = PolicyProcessorPipeline.from_pretrained(
        str(MODEL_DIR), "policy_postprocessor.json", local_files_only=True
    )
    started = time.time()


def _image(data: str) -> torch.Tensor:
    raw = base64.b64decode(data)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    if image.size != (256, 256):
        image = image.resize((256, 256))
    array = np.asarray(image, dtype=np.float32) / 255.0
    # Official 4D [B=1, C=3, H=256, W=256] tensor matching lerobot_eval
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


@app.get("/health")
def health() -> dict[str, object]:
    _load()
    vram_mb = (
        round(torch.cuda.memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0
    )
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0
    )
    return {
        "ok": policy is not None,
        "model": str(MODEL_DIR),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "vram_mb": vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "uptime_s": round(time.time() - started, 2) if started else 0.0,
    }


@app.post("/reset")
def reset() -> dict[str, object]:
    _load()
    assert policy is not None
    policy.reset()
    return {"ok": True}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    _load()
    assert policy is not None and pre is not None and post is not None
    t0 = time.monotonic()
    images = [_image(item) for item in request.images]
    if len(images) == 1:
        images.append(images[0])
    # Official LeRobot LIBERO keys (mapped via policy_preprocessor rename_map -> camera1/camera2)
    batch = {
        "observation.images.image": images[0],
        "observation.images.image2": images[1],
        "observation.state": torch.tensor(request.state, dtype=torch.float32).unsqueeze(0),
        "task": request.task,
    }
    processed = pre(batch)
    with torch.inference_mode():
        actions = policy.predict_action_chunk(processed)
    decoded = post({"action": actions})
    values = decoded["action"]
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[0]
    n_steps = max(1, min(int(request.n_steps), int(values.shape[0])))
    inference_ms = round((time.monotonic() - t0) * 1000.0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0
    )
    return {
        "actions": values[:n_steps].tolist(),
        "shape": list(values.shape),
        "inference_ms": inference_ms,
        "peak_vram_mb": peak_vram_mb,
    }


@app.post("/shutdown")
def shutdown() -> dict[str, object]:
    os._exit(0)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=18766, log_level="warning")
