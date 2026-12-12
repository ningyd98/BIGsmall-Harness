"""Local three-view planner and the public, task-independent action language."""

from __future__ import annotations

import base64
import io
import re
import time
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from bigsmall_harness.models.gateway import ModelGateway, ModelProfile, ModelUnavailableError

from .camera_geometry import annotate_camera

MODEL = "Qwen3.5-9B-MLX-4bit"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
Coord = Annotated[int, Field(ge=0, le=1000)]
Yaw = Annotated[float, Field(ge=-180, le=180)]
Delta = Annotated[float, Field(ge=-0.15, le=0.15)]
Height = Annotated[float, Field(ge=0.0, le=0.28)]
Arm = Literal["left", "right"]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    prior_outcome: Literal["verified", "failed", "uncertain"] = "uncertain"


class Pick(Decision):
    primitive: Literal["APPROACH_AND_GRASP"]
    arm: Arm | None = None
    u_norm: Coord
    v_norm: Coord
    z_offset_m: Height
    yaw_deg: Yaw


class Place(Decision):
    primitive: Literal["MOVE_AND_PLACE"]
    arm: Arm | None = None
    u_norm: Coord
    v_norm: Coord
    z_release_m: Height
    yaw_deg: Yaw


class Slide(Decision):
    primitive: Literal["PUSH_OR_SLIDE"]
    arm: Arm | None = None
    start_u: Coord
    start_v: Coord
    end_u: Coord
    end_v: Coord
    z_m: Height


class Adjust(Decision):
    primitive: Literal["ADJUST_EE_DELTA"]
    arm: Arm
    dx: Delta
    dy: Delta
    dz: Delta
    dyaw_deg: Yaw
    gripper: Annotated[float, Field(ge=0, le=1)]


class Home(Decision):
    primitive: Literal["RESET_ARM_HOME"]
    arm: Arm


class Hold(Decision):
    primitive: Literal["WAIT", "DONE"]


Plan = Pick | Place | Slide | Adjust | Home | Hold
_DECODER: TypeAdapter[Plan] = TypeAdapter(Annotated[Plan, Field(discriminator="primitive")])
_SYSTEM = (
    """Control two grippers. Last images: head, left wrist, right wrist. Earlier = history.
One compact JSON object only. Head grid: u right, v down. Aim at a graspable edge.
u_norm/v_norm are INTEGERS 0..1000 (NEVER 0..1 decimals). Same for start_u/start_v/end_u/end_v.
arm left/right; heights metres above table; yaw_deg; gripper 0 closed, 1 open.
Use APPROACH_AND_GRASP first, then MOVE_AND_PLACE only while holding the object.
APPROACH_AND_GRASP: arm,u_norm,v_norm,z_offset_m,yaw_deg (closes and lifts)
MOVE_AND_PLACE: arm,u_norm,v_norm,z_release_m,yaw_deg (opens)
PUSH_OR_SLIDE: arm,start_u,start_v,end_u,end_v,z_m
ADJUST_EE_DELTA: arm,dx,dy,dz,dyaw_deg,gripper (metres, max .15)
RESET_ARM_HOME: arm. WAIT or DONE: no parameters.
Include primitive and prior_outcome: uncertain, failed if missed, verified only on visible effect.
If held after lift, place with that arm. DONE only on visible completion. No prose. Example:
"""
    '{"primitive":"APPROACH_AND_GRASP","arm":"left","u_norm":420,"v_norm":560,'
    '"z_offset_m":0.04,"yaw_deg":0,"prior_outcome":"uncertain"}'
)


def _jpeg(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_views(rgb: dict[str, np.ndarray]) -> list[str]:
    return [
        _jpeg(annotate_camera(rgb[camera], camera, width=width))
        for camera, width in zip(CAMERAS, (384, 224, 224), strict=True)
    ]


def history_view(url: str) -> str:
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return _jpeg(image.resize((160, 120), Image.Resampling.LANCZOS))


@dataclass(frozen=True)
class Inference:
    decision: Plan | None
    error: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    images: int


def parse_decision(text: str) -> Plan:
    wrapped = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.I | re.S)
    return _DECODER.validate_json(wrapped.group(1) if wrapped else text)


class OMLXPlanner:
    def __init__(
        self,
        *,
        model: str = MODEL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        profile = ModelProfile(
            tier="edge",
            provider="openai_compatible",
            base_url="http://127.0.0.1:18234/v1",
            model=model,
            api_key_env="OMLX_API_KEY",
            supports_vision=True,
            timeout_s=60,
            max_latency_ms=60000,
        )
        self.gateway = ModelGateway([profile], transport=transport)

    def plan(self, prompt: str, history: list[str], views: list[str]) -> Inference:
        if len(views) != 3:
            raise ValueError("Current observation must contain all three RGB cameras")
        images = [*history, *views]
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": content},
        ]
        start = time.monotonic()
        try:
            response = self.gateway.complete_edge(
                messages,
                max_output_tokens=220,
                chat_template_kwargs={"enable_thinking": False},
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "tabletop_action",
                        "schema": _DECODER.json_schema(),
                        "strict": True,
                    },
                },
            )
        except ModelUnavailableError:
            return Inference(None, "transport", (time.monotonic() - start) * 1000, None, None, 0)
        try:
            decision = parse_decision(response.text)
        except ValidationError:
            decision = None
        return Inference(
            decision,
            None if decision else "schema",
            response.latency_ms,
            response.prompt_tokens,
            response.completion_tokens,
            len(images),
        )
