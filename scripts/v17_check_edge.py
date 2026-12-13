"""Check a local RGB response using a public, already-recorded first frame.

Run from the frozen checkout, sourcing only the Mac environment file.
No API response text, system credentials or authorization headers are logged.
"""

import base64
import json
import os
import time
from pathlib import Path

import cv2
import httpx

if __name__ == "__main__":
    if (
        not os.getenv("OMLX_API_KEY")
        or os.getenv("BIGSMALL_VLM_ALLOW_PAID_CALL") == "true"
        or os.getenv("OPENAI_API_KEY")
    ):
        raise SystemExit("Load only the local Mac configuration")
    root = Path("results/v17_robodojo")
    name = "Qwen3.5-9B-MLX-4bit"
    record = json.loads(next((root / "formal").glob("*/*/M_edge_9b/record.json")).read_text())
    head = cv2.VideoCapture(record["videos"][0])
    ok, img = head.read()
    head.release()
    assert ok
    ok, payload = cv2.imencode(".jpg", cv2.resize(img, (384, 288)))
    assert ok
    schema = {
        "type": "object",
        "properties": {"scene": {"type": "string", "enum": ["tabletop", "other"]}},
        "required": ["scene"],
        "additionalProperties": False,
    }
    body = {
        "model": name,
        "max_tokens": 60,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "scene", "strict": True, "schema": schema},
        },
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Is this a tabletop scene? Classify strictly as JSON.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(payload).decode()
                        },
                    },
                ],
            }
        ],
    }
    start = time.monotonic()
    d = dict(model=name, validated_rgb=False, cloud_calls=0, source=record["run_id"])
    try:
        with httpx.Client(timeout=85, trust_env=False, follow_redirects=False) as client:
            res = client.post(
                "http://127.0.0.1:18234/v1/chat/completions",
                headers={"Authorization": "Bearer " + os.environ["OMLX_API_KEY"]},
                json=body,
            )
            d["status"] = res.status_code
            if res.status_code == 200:
                d["validated_rgb"] = json.loads(res.json()["choices"][0]["message"]["content"]) == {
                    "scene": "tabletop"
                }
    except Exception as e:
        d["exception"] = type(e).__name__
    d.update(checked_at=time.time(), latency_s=round(time.monotonic() - start, 3))
    path = (
        root
        / "preflight"
        / (
            "edge-image-ready.json"
            if d["validated_rgb"]
            else f"edge-image-unavailable-{time.time_ns()}.json"
        )
    )
    path.write_text(json.dumps(d, indent=2))
    print(d)
    if not d["validated_rgb"]:
        raise SystemExit(1)
