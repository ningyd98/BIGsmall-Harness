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
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from bigsmall_harness.models.gateway import ModelGateway, ModelProfile, ModelUnavailableError

from .camera_geometry import annotate_camera

MODEL = "Qwen3.5-9B-MLX-4bit"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
Coord = Annotated[float, Field(ge=0, le=1000)]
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
_SYSTEM = """You control two simulated X5 grippers. Choose one short action from what you SEE.
The last three images are the current head view, left wrist, right wrist, in that order.
Previous images, if present, precede the current set. Head coordinates are u right/v down,
both 0..1000. Mark a visible object's graspable point or a visible placement destination.
Reply in JSON, never function notation. For example a release uses the form
{"primitive":"MOVE_AND_PLACE","arm":"right","u_norm":620,"v_norm":430,"z_release_m":0.05,
"yaw_deg":0,"prior_outcome":"verified"}. Choose your own action and measured coordinates.
Use the exact field names from the following list of actions:
APPROACH_AND_GRASP: arm,u_norm,v_norm,z_offset_m,yaw_deg (opens, descends, closes, lifts).
MOVE_AND_PLACE: arm,u_norm,v_norm,z_release_m,yaw_deg (carries, lowers, opens, retracts).
PUSH_OR_SLIDE: arm,start_u,start_v,end_u,end_v,z_m.
ADJUST_EE_DELTA: arm,dx,dy,dz,dyaw_deg,gripper (world metres; gripper 0 closed, 1 open).
RESET_ARM_HOME: arm. WAIT or DONE: no action parameters. arm is left or right.
For pick, place and slide, heights are fingertip metres ABOVE the tabletop (0..0.28).
yaw_deg rotates the gripper around vertical. Deltas are signed metres, max 0.15 per axis.
Add prior_outcome: verified, failed or uncertain. Use verified only when the last manipulation's
intended effect is visible (object held after lift, released on target, or displaced by push).
Report failed for visible empty grasp or missed placement. Wrist motion alone proves nothing.
Use uncertain at start. Continue until the instruction is visibly satisfied. No prose."""


def encode_views(rgb: dict[str, np.ndarray]) -> list[str]:
    urls = []
    for camera in CAMERAS:
        buffer = io.BytesIO()
        annotate_camera(rgb[camera], camera).save(buffer, format="JPEG", quality=78)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        urls.append("data:image/jpeg;base64," + encoded)
    return urls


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
