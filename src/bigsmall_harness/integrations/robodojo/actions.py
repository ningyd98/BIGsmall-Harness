"""A world-frame direct move or a camera-grounded two-stage operation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from bigsmall_harness.policies.wrist_fine_align import WristFineAlignController

from .direct_eef import (
    AXES,
    MIN_GRASP_Z,
    TABLE_SURFACE_Z,
    TABLETOP_FLOOR_Z,
    flange_to_grasp_values,
    grasp_values_to_flange,
    grasp_xyz,
)
from .omlx_planner import Arm, Coord
from .servo import Patch, locate, patches, reticle, wrist_residual

OFF = {"left": 0, "right": 8}
KINDS = {"Pick": "APPROACH_AND_GRASP", "Place": "MOVE_AND_PLACE", "Slide": "PUSH_OR_SLIDE"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DirectTarget(Strict):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    yaw_deg: float | None = None
    dx: float | None = None
    dy: float | None = None
    dz: float | None = None
    dpitch: float | None = None
    droll: float | None = None
    dyaw: float | None = None
    gripper: float | None = Field(default=None, ge=0, le=1)

    def resolve(self, current: np.ndarray) -> np.ndarray:
        v = flange_to_grasp_values(current[:7])
        changes = self.model_dump(exclude_none=True)
        if not changes:
            raise ValueError("no named dimension")
        for i, axis in enumerate(AXES):
            name = "d" + axis.removesuffix("_deg")
            if axis in changes and name in changes:
                raise ValueError("ambiguous target")
            v[axis] = changes.get(axis, v[axis]) + changes.get(name, 0.0) * (
                0.001 if i < 3 else 1.0
            )
        if v["z"] < MIN_GRASP_Z or abs(v["roll_deg"]) > 90 or max(abs(v[k]) for k in AXES[:3]) > 2:
            raise ValueError("invalid direct move")
        if abs(v["pitch_deg"]) + abs(v["roll_deg"]) < 1e-6:
            v["z"] = max(v["z"], TABLETOP_FLOOR_Z)
        return np.asarray(np.r_[grasp_values_to_flange(v), changes.get("gripper", current[7])])


class MoveGraspPoint(Strict):
    primitive: Literal["MoveGraspPoint"]
    left: DirectTarget | None = None
    right: DirectTarget | None = None

    def poses(self, state: np.ndarray) -> dict[int, np.ndarray]:
        out = {
            off: t.resolve(state[off : off + 8])
            for off, t in ((0, self.left), (8, self.right))
            if t
        }
        if not out:
            raise ValueError("no arm selected")
        return out


class Manipulation(Strict):
    primitive: Literal["Pick", "Place", "Slide"]
    arm: Arm
    u: Coord
    v: Coord
    height_mm: int = Field(ge=0, le=220)
    yaw_deg: float = Field(ge=-180, le=180)
    end_u: Coord | None = None
    end_v: Coord | None = None

    @model_validator(mode="after")
    def slide_end(self) -> Manipulation:
        if self.primitive == "Slide" and (self.end_u is None or self.end_v is None):
            raise ValueError("slide endpoint missing")
        return self


class Transfer(Strict):
    """One compact planning response: the destination is visible before occlusion."""

    primitive: Literal["Pick", "Place", "Slide", "Orient", "Home", "Done", "Stack", "Enclose"]
    arm: Arm
    u: Coord
    v: Coord
    end_u: Coord
    end_v: Coord
    height_mm: int = Field(ge=0, le=220)
    release_mm: int = Field(ge=0, le=220)
    yaw_deg: float = Field(ge=-180, le=180)

    def action(self) -> Manipulation:
        return Manipulation.model_validate(self.model_dump(exclude={"release_mm"}))

    def destination(self) -> Manipulation:
        return Manipulation(
            primitive="Place",
            arm=self.arm,
            u=self.end_u,
            v=self.end_v,
            height_mm=self.release_mm,
            yaw_deg=self.yaw_deg,
        )


class Home(Strict):
    primitive: Literal["Home", "Done"]


class Fine(Strict):
    dx: float = Field(ge=-60, le=60)
    dy: float = Field(ge=-60, le=60)
    dz: float = Field(ge=-30, le=30)
    dyaw: float = Field(ge=-45, le=45)
    confidence: float = Field(ge=0, le=1)


class Review(Strict):
    outcome: Literal["succeeded", "failed", "uncertain"]
    evidence: str = Field(max_length=180)
    confidence: float = Field(ge=0, le=1)


type Plan = Manipulation | MoveGraspPoint | Home
PLANS: TypeAdapter[Plan] = TypeAdapter(Annotated[Plan, Field(discriminator="primitive")])


@dataclass
class Stage:
    name: str
    poses: dict[int, np.ndarray]
    dwell: int = 0


@dataclass
class Target:
    plan: Manipulation
    point: np.ndarray
    patch: Patch | None
    offset: np.ndarray
    yaw: float
    slide_end: np.ndarray | None
    uv: tuple[int, int]

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.point[0]), float(self.point[1])

    @property
    def off(self) -> int:
        return OFF[self.plan.arm]

    def pose(self, point: np.ndarray, grip: float) -> np.ndarray:
        v = dict(zip(AXES, (*point, 0.0, 0.0, self.yaw), strict=True))
        return np.asarray(np.r_[grasp_values_to_flange(v), grip])

    def hover(self, grip: float) -> Stage:
        carry = grip if self.plan.primitive == "Place" else float(self.plan.primitive == "Pick")
        return Stage("hover", {self.off: self.pose(self.point + [0, 0, 0.10], carry)})

    def refine(self, fine: Fine, rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        grasp = grasp_xyz(state[self.off : self.off + 7])
        depth = float(grasp[2] - self.point[2])
        delta = np.array([fine.dx, fine.dy]) * 0.001 if fine.confidence >= 0.5 else np.zeros(2)
        if np.linalg.norm(self.offset) > 0.01:
            # Do not apply the planned rim offset twice if the VLM repeats it.
            delta = np.clip(delta, -0.006, 0.006)
        if self.patch and self.plan.primitive == "Pick":
            choices = [p for p in patches(rgb, wrist=True) if p.color == self.patch.color]
            near = min(choices, key=lambda p: math.dist((p.u, p.v), reticle(depth)), default=None)
            if near and near.area > 1800 and 5 < near.u < 635 and 5 < near.v < 475:
                measured = wrist_residual((near.u, near.v), depth, self.yaw) + self.offset
                if np.linalg.norm(measured) < 0.045:
                    delta = 0.85 * measured + 0.15 * delta
        ctrl = WristFineAlignController(max_step_m=0.025)
        correction = ctrl.from_world_residual(
            target_xyz=(float(delta[0]), float(delta[1]), 0.0), tcp_xyz=(0.0, 0.0, 0.0)
        )
        updated = grasp.copy()
        if self.plan.primitive == "Place" and self.patch:
            # Occluded supports are anchored in the unoccluded pre-grasp frame.
            if not any(p.color == self.patch.color for p in patches(rgb, wrist=True)):
                return self.point.copy()
            correction = ctrl.from_world_residual(
                target_xyz=(
                    float(np.clip(delta[0], -0.005, 0.005)),
                    float(np.clip(delta[1], -0.005, 0.005)),
                    0.0,
                ),
                tcp_xyz=(0.0, 0.0, 0.0),
            )
        updated[:2] += [correction.dx_m, correction.dy_m]
        updated[2] = max(TABLETOP_FLOOR_Z, self.point[2] + np.clip(fine.dz, -10, 10) * 0.001)
        self.yaw += float(np.clip(fine.dyaw, -15, 15))
        return updated

    def finish(self, point: np.ndarray, grip: float) -> list[Stage]:
        def stage(name: str, where: np.ndarray, g: float, dwell: int = 0) -> Stage:
            return Stage(name, {self.off: self.pose(where, g)}, dwell)

        above = point + [0, 0, 0.10]
        stages = [stage("align", above, grip), stage("descend", point, grip)]
        if self.slide_end is not None:
            point = self.slide_end.copy()
            point[2] = max(TABLETOP_FLOOR_Z, point[2])
            stages.append(stage("slide", point, grip))
        else:
            grip = float(self.plan.primitive == "Place")
            stages.extend(
                [
                    stage("release" if grip else "close", point, grip, 6),
                    stage("settle", point, grip, 5),
                ]
            )
        stages.append(stage("lift", point + [0, 0, 0.10], grip))
        return stages


def ground(plan: Manipulation, regions: list[Patch], carry_offset: np.ndarray) -> Target:
    height = max(0.0075, plan.height_mm * 0.001)
    place = plan.primitive == "Place"
    # Release height is not the height of the support visible in the head image.
    point, patch = locate((plan.u, plan.v), min(height, 0.02) if place else height, regions)
    offset = carry_offset.copy() if place else np.zeros(2)
    yaw = plan.yaw_deg
    if patch and plan.primitive == "Pick":
        radius = patch.radius(point[2])
        if radius > 0.045 and patch.area > 0.55 * patch.width * patch.height:
            # Pinch a rim on the near side of a span wider than the open jaws.
            offset[0] = (-1 if plan.arm == "left" else 1) * min(0.075, 0.84 * radius)
            yaw = 0.0
    if patch and plan.primitive == "Pick" and np.linalg.norm(offset) > 0.01:
        height = float(np.clip(height, 0.033, 0.045))
    if place and patch:
        # A broad support is visible at the rim, not the height of the release.
        surface = 0.042 if patch.radius(point[2]) > 0.045 else 0.016
        point, _ = locate((plan.u, plan.v), surface, regions)
    point[:2] += offset
    point[2] = max(TABLETOP_FLOOR_Z, TABLE_SURFACE_Z + height)
    end = None
    if plan.primitive == "Slide":
        assert plan.end_u is not None and plan.end_v is not None
        end, _ = locate((plan.end_u, plan.end_v), height, [])
    uv = (patch.u, patch.v) if patch else (round(plan.u * 0.639), round(plan.v * 0.479))
    return Target(plan, point, patch, offset, yaw, end, uv)


def geometry_proposals(
    regions: list[Patch], anchor: Patch | None
) -> dict[str, list[tuple[Patch, Patch]]]:
    """Feasible relations, ranked by lateral separation and appearance, in native RGB.

    A many-to-one operation needs a common support. A one-to-one match
    instead needs disjoint pairs. The planner selects the relation and item.
    """
    pairs: dict[str, list[tuple[Patch, Patch]]] = {"Stack": [], "Enclose": []}
    objects = sorted(
        [p for p in regions if p.area >= 140 and 0.55 <= p.width / p.height <= 1.8],
        key=lambda p: p.u,
    )
    large = [p for p in objects if p.width >= 25 and p.area > 420]
    for item in large:
        similar = [
            p for p in large if p.color == item.color and 0.68 <= item.width / p.width <= 1.47
        ]
        if len(similar) < 2:
            continue
        support = anchor or min(similar, key=lambda p: sum(abs(p.u - o.u) for o in similar))
        if (
            support.color == item.color
            and math.dist((item.u, item.v), (support.u, support.v)) > item.width * 0.65
        ):
            pairs["Stack"].append((item, support))
    free = list(large)
    for small in objects:
        choices = [
            p
            for p in free
            if 0.20 <= small.width / p.width <= 0.67
            and small.area < p.area * 0.48
            and abs(p.u - small.u) < p.width * 1.5
        ]
        if choices:
            cover = min(choices, key=lambda p: abs(p.u - small.u) + 0.15 * abs(p.v - small.v))
            pairs["Enclose"].append((cover, small))
            free.remove(cover)
    return pairs


def resolve_relation(
    choice: Transfer, proposals: dict[str, list[tuple[Patch, Patch]]], instruction: str
) -> Transfer | None:
    """Bind relational predictions to the closest physically distinct feasible pair."""
    if choice.primitive not in proposals:
        return choice
    options = proposals[choice.primitive]
    if not options:
        return None
    order = instruction.lower().replace("-", " ")
    if choice.primitive == "Enclose" and "left to right" in order:
        source, dest = min(options, key=lambda o: o[1].u)
    elif choice.primitive == "Enclose" and "right to left" in order:
        source, dest = max(options, key=lambda o: o[1].u)
    else:
        source, dest = min(options, key=lambda o: math.dist(o[0].grid(), (choice.u, choice.v)))
    u, v = source.grid()
    end_u, end_v = dest.grid()
    arm = choice.arm if abs(u - 500) < 35 else "left" if u < 500 else "right"
    # Rim contact and enclosure clearance depend on the apparent span in metres.
    xyz, _ = locate((u, v), 0.04, [source])
    radius = source.radius(xyz[2])
    height = round(np.clip(radius * 0.8, 0.025, 0.040) * 1000)
    release = (
        height + round(min(0.05, radius * 0.74) * 1000)
        if choice.primitive == "Stack"
        else height + 15
    )
    return Transfer(
        primitive="Pick",
        arm=arm,
        u=u,
        v=v,
        end_u=end_u,
        end_v=end_v,
        height_mm=height,
        release_mm=release,
        yaw_deg=0,
    )
