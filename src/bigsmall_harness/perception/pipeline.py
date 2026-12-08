"""Compose proprioception and optional asynchronous scene estimates."""

from __future__ import annotations

import base64
import io
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from types import TracebackType
from typing import Annotated, Any, Self

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, StrictBool, StrictInt

from bigsmall_harness.core.clock import ClockDomain
from bigsmall_harness.core.evidence import finite_coordinates as _finite_coordinates
from bigsmall_harness.models import ModelGateway, ModelUnavailableError
from bigsmall_harness.perception.models import ArmState, EntityState, SceneGraph, WorldState
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload

Vec3 = tuple[float, float, float]
FrameKey = tuple[str, ClockDomain, str, float, str]
_ZERO_VELOCITY: Vec3 = (0.0, 0.0, 0.0)
_RGBD_SPEED_DEADBAND_M_S = 0.008
_RGBD_SPEED_MARGIN = 1.25
_RGBD_MIN_FRAME_INTERVAL_S = 0.0001
_RGBD_BASELINE_GEOMETRIC_ERROR_M = 0.0025
_RGBD_MEASUREMENTS = frozenset(
    {
        "online_target_center_m",
        "online_goal_center_m",
        "online_geometric_error_bound_m",
        "online_goal_geometric_error_bound_m",
        "online_valid_depth_fraction",
    }
)

# Calibrated orthographic RGB-D sensor used by the opt-in fake workstation.
SYNTHETIC_TABLETOP_CALIBRATION = "fake-tabletop-orthographic-v1"
TABLETOP_MARKERS = {
    "target": (238, 183, 99),
    "goal": (103, 209, 148),
    "container_closed": (178, 128, 224),
    "container_open": (245, 144, 172),
}


def _frame_key(observation: ObservationPayload) -> FrameKey:
    timestamp_s = (
        observation.sim_time_s
        if observation.clock_domain == "SIM_TIME_V1"
        else observation.wall_time_s
    )
    return (
        observation.episode_id,
        observation.clock_domain,
        observation.calibration_version,
        timestamp_s,
        observation.observation_id,
    )


def _vision_valid(observation: ObservationPayload) -> bool:
    return observation.sensor_status == "VALID" and observation.identity_status == "CONFIRMED"


def _uses_online_rgbd(observation: ObservationPayload) -> bool:
    return (
        observation.calibration_version != SYNTHETIC_TABLETOP_CALIBRATION
        and not _RGBD_MEASUREMENTS.isdisjoint(observation.metadata)
    )


def _nonnegative_bound(raw: Any) -> float | None:
    bound = _finite_coordinates((raw,), 1)
    return bound[0] if bound is not None and bound[0] >= 0.0 else None


def _rgbd_geometric_error_m(observation: ObservationPayload, configured_m: float) -> float:
    measured = _nonnegative_bound(observation.metadata.get("online_geometric_error_bound_m"))
    if measured is not None:
        return max(configured_m, measured)
    depth = _finite_coordinates((observation.metadata.get("online_valid_depth_fraction"),), 1)
    if depth is not None and 0.0 <= depth[0] <= 1.0:
        return max(configured_m, _RGBD_BASELINE_GEOMETRIC_ERROR_M / max(0.1, depth[0]))
    return configured_m


@lru_cache(maxsize=8)
def _tabletop_marker_positions(frame: CameraFramePayload) -> dict[str, Vec3]:
    if (
        frame.rgb_png_base64 is None
        or frame.depth_float32_base64 is None
        or frame.intrinsics is None
        or frame.camera_to_world is None
        or _finite_coordinates(frame.intrinsics, 4) is None
        or _finite_coordinates(frame.camera_to_world, 16) is None
    ):
        return {}
    sx, sy, cx, cy = frame.intrinsics
    if sx <= 0 or sy <= 0:
        return {}
    try:
        with Image.open(io.BytesIO(base64.b64decode(frame.rgb_png_base64, validate=True))) as im:
            if im.size != (frame.width, frame.height):
                return {}
            rgb = np.asarray(im.convert("RGB"))
        depth = np.frombuffer(
            base64.b64decode(frame.depth_float32_base64, validate=True), dtype="<f4"
        ).reshape(frame.height, frame.width)
    except (ValueError, OSError, Image.DecompressionBombError):
        return {}

    transform = np.asarray(frame.camera_to_world).reshape(4, 4)
    valid = np.isfinite(depth) & (depth > 0)
    positions = {}
    for name, color in TABLETOP_MARKERS.items():
        v, u = np.nonzero(np.all(rgb == color, axis=2) & valid)
        if u.size >= 9:
            # Orthographic calibration uses pixels/metre and each marker's sensed depth.
            point = transform @ np.array(
                [(u.mean() - cx) / sx, (v.mean() - cy) / sy, np.median(depth[v, u]), 1.0]
            )
            positions[name] = (float(point[0]), float(point[1]), float(point[2]))
    return positions


class PerceptionNode(ABC):
    @abstractmethod
    def process(self, observation: ObservationPayload, state: WorldState) -> WorldState:
        """Return the next state estimate for this observation."""


class ProprioStateNode(PerceptionNode):
    def process(self, observation: ObservationPayload, state: WorldState) -> WorldState:
        tcp = _finite_coordinates(observation.tcp_pose, 6)
        proprio = {
            **state.proprio,
            "tcp_pose": observation.tcp_pose,
            "gripper_open": observation.gripper_open,
            "estop_engaged": observation.estop_engaged,
        }
        predicates = {
            **state.predicates,
            **observation.active_effects,
            "gripper_open": observation.gripper_open,
            "gripper_closed": not observation.gripper_open,
            "estop_engaged": observation.estop_engaged,
            "estop_clear": not observation.estop_engaged,
            "workspace_observed": bool(observation.cameras)
            or ("proprio" in observation.available_sensors and tcp is not None),
            "hand_empty": observation.active_effects.get("holding_object") is False,
            "target_visible": False,
            "target_localized": False,
            "grasp_aligned": False,
            "goal_localized": False,
            "container_handle_localized": False,
        }
        entities = dict(state.entities)
        arm_states: dict[str, ArmState] = {}
        raw_arms = observation.metadata.get("arms")
        if isinstance(raw_arms, dict):
            for arm_id, raw in raw_arms.items():
                if not isinstance(raw, dict):
                    continue
                try:
                    arm_states[str(arm_id)] = ArmState(
                        arm_id=str(arm_id),
                        tcp_pose=tuple(raw.get("tcp_pose", (0.0, 0.0, 0.0))),
                        gripper_width_m=float(raw.get("gripper_width_m", 0.0)),
                        holding=bool(raw.get("holding", False)),
                    )
                except (TypeError, ValueError):
                    continue
        geometric_error_m = state.geometric_error_bound_m
        if observation.calibration_version == SYNTHETIC_TABLETOP_CALIBRATION:
            self._process_tabletop(observation, state, tcp, entities, predicates, proprio)
        elif _uses_online_rgbd(observation):
            geometric_error_m = _rgbd_geometric_error_m(observation, geometric_error_m)
            self._process_rgbd(
                observation, state, tcp, geometric_error_m, entities, predicates, proprio
            )
        elif _vision_valid(observation):
            xy = _finite_coordinates(observation.metadata.get("estimated_target_xy"), 2)
            if xy is not None:
                proprio["estimated_target_xy"] = xy
                entities["target"] = EntityState(
                    entity_id="target",
                    label="目标物体",
                    position_uncertainty_m=geometric_error_m,
                    confidence=1.0,
                    observed_at_s=state.timestamp_s,
                    source_camera="overhead_rgbd",
                )
                predicates["target_visible"] = True
        return state.model_copy(
            update={
                "entities": entities,
                "predicates": predicates,
                "proprio": proprio,
                "geometric_error_bound_m": geometric_error_m,
                "arms": arm_states,
            }
        )

    @staticmethod
    def _build_table_anchors(
        table_center: tuple[float, ...] | None,
        bounds_xy: tuple[float, ...] | None,
        goal: tuple[float, ...] | None,
    ) -> dict[str, list[float]]:
        anchors: dict[str, list[float]] = {}
        if goal is not None:
            anchors["goal"] = [round(goal[0], 5), round(goal[1], 5), round(goal[2], 5)]
        if table_center is None:
            return anchors
        z = round(table_center[2], 5)
        cx = round(max(0.18, min(0.60, table_center[0])), 5)
        cy = round(max(-0.32, min(0.32, table_center[1])), 5)
        anchors["table_center"] = [cx, cy, z]
        if bounds_xy is not None:
            rx0 = max(bounds_xy[0] + 0.18, 0.20)
            rx1 = min(bounds_xy[1] - 0.18, 0.52)
            ry0 = max(bounds_xy[2] + 0.16, -0.24)
            ry1 = min(bounds_xy[3] - 0.16, 0.24)
            if rx0 <= rx1 and ry0 <= ry1:
                max_radius = 0.515

                def _reach_point(px: float, py: float) -> list[float]:
                    radius = math.hypot(px, py)
                    if radius > max_radius and radius > 1e-6:
                        scale = max_radius / radius
                        px *= scale
                        py *= scale
                    return [round(px, 5), round(py, 5), z]

                x_mid = min(cx, rx1)
                y_mid = cy
                anchors.update(
                    {
                        "table_left": _reach_point(rx0, y_mid),
                        "table_right": _reach_point(rx1, y_mid),
                        "table_upper": _reach_point(min(x_mid, 0.42), ry1),
                        "table_lower": _reach_point(min(x_mid, 0.42), ry0),
                        "table_upper_left": _reach_point(rx0, ry1),
                        "table_upper_right": _reach_point(rx1, ry1),
                        "table_lower_left": _reach_point(rx0, ry0),
                        "table_lower_right": _reach_point(rx1, ry0),
                    }
                )
        return anchors

    @staticmethod
    def _process_rgbd(
        observation: ObservationPayload,
        state: WorldState,
        tcp: tuple[float, ...] | None,
        target_error_m: float,
        entities: dict[str, EntityState],
        predicates: dict[str, bool],
        proprio: dict[str, Any],
    ) -> None:
        predicates["object_at_goal"] = False
        predicates["object_placed"] = False
        predicates["table_localized"] = False
        if not _vision_valid(observation):
            return

        target = _finite_coordinates(observation.metadata.get("online_target_center_m"), 3)
        goal = _finite_coordinates(observation.metadata.get("online_goal_center_m"), 3)
        table_center = _finite_coordinates(observation.metadata.get("online_table_center_m"), 3)
        table_bounds = _finite_coordinates(observation.metadata.get("online_table_bounds_xy_m"), 4)
        camera_id = observation.cameras[0].camera_id if observation.cameras else "overhead_rgbd"
        goal_measurement = _nonnegative_bound(
            observation.metadata.get("online_goal_geometric_error_bound_m")
        )
        goal_error_m = (
            max(state.geometric_error_bound_m, goal_measurement)
            if goal_measurement is not None
            else target_error_m
        )
        for entity_id, label, position, error_m in (
            ("target", "目标物体", target, target_error_m),
            ("goal", "目标区", goal, goal_error_m),
            ("table_center", "桌子正中心", table_center, goal_error_m),
        ):
            if position is not None:
                entities[entity_id] = EntityState(
                    entity_id=entity_id,
                    label=label,
                    position_m=(position[0], position[1], position[2]),
                    position_uncertainty_m=error_m,
                    confidence=1.0,
                    observed_at_s=state.timestamp_s,
                    source_camera=camera_id,
                )
        if table_bounds is not None:
            proprio["table_bounds_xy_m"] = [round(v, 5) for v in table_bounds]
        anchors = ProprioStateNode._build_table_anchors(table_center, table_bounds, goal)
        if anchors:
            proprio["table_anchors_m"] = anchors

        holding = observation.active_effects.get("holding_object") is True
        aligned = observation.active_effects.get("grasp_aligned")
        at_goal = (
            target is not None
            and goal is not None
            and not holding
            and observation.active_effects.get("object_at_goal", False)
        )
        placed = (
            target is not None
            and not holding
            and observation.active_effects.get("object_placed", at_goal)
        )
        predicates.update(
            target_visible=target is not None,
            target_localized=target is not None,
            goal_localized=goal is not None,
            table_localized=table_center is not None,
            grasp_aligned=target is not None
            and not holding
            and (
                aligned
                if aligned is not None
                else tcp is not None and math.dist(target, tcp[:3]) <= 0.02
            ),
            object_at_goal=at_goal,
            object_placed=placed,
        )

    @staticmethod
    def _process_tabletop(
        observation: ObservationPayload,
        state: WorldState,
        tcp: tuple[float, ...] | None,
        entities: dict[str, EntityState],
        predicates: dict[str, bool],
        proprio: dict[str, Any],
    ) -> None:
        camera = next(
            (
                frame
                for frame in observation.cameras
                if frame.camera_id == "overhead_rgbd"
                and frame.calibration_version == SYNTHETIC_TABLETOP_CALIBRATION
            ),
            None,
        )
        measured = (
            _tabletop_marker_positions(camera)
            if camera is not None and _vision_valid(observation)
            else {}
        )
        target = measured.get("target")
        goal = measured.get("goal")
        opened = measured.get("container_open")
        closed = measured.get("container_closed")
        # Two mutually exclusive marker states are needed for a reliable lid reading.
        handle = (opened or closed) if (opened is None) != (closed is None) else None
        proprio["table_anchors_m"] = {
            **({"goal": [round(v, 5) for v in goal]} if goal is not None else {}),
            "table_center": [0.40, 0.0, 0.04],
            "table_left": [0.25, 0.0, 0.04],
            "table_right": [0.55, 0.0, 0.04],
            "table_upper": [0.40, 0.20, 0.04],
            "table_lower": [0.40, -0.20, 0.04],
        }
        for entity_id, label, position in (
            ("target", "目标物体", target),
            ("goal", "目标区", goal),
            ("table_center", "桌子正中心", (0.40, 0.0, 0.04)),
            ("container_handle", "容器把手", handle),
        ):
            if position is not None:
                entities[entity_id] = EntityState(
                    entity_id=entity_id,
                    label=label,
                    position_m=position,
                    position_uncertainty_m=state.geometric_error_bound_m,
                    confidence=1.0,
                    observed_at_s=state.timestamp_s,
                    source_camera="overhead_rgbd",
                )

        opening = _finite_coordinates([observation.metadata.get("gripper_opening_m")], 1)
        aperture = opening[0] if opening is not None else -1.0
        aperture_valid = "gripper_encoder" in observation.available_sensors and 0 <= aperture <= 0.1
        if aperture_valid:
            proprio["gripper_opening_m"] = aperture
        closed_empty = aperture_valid and aperture <= 0.01 and not observation.gripper_open
        open_empty = aperture_valid and aperture >= 0.07 and observation.gripper_open
        contact = aperture_valid and 0.01 < aperture < 0.07 and not observation.gripper_open
        distance = (
            math.dist(target, tcp[:3]) if target is not None and tcp is not None else math.inf
        )
        predicates.update(
            target_visible=target is not None,
            target_localized=target is not None,
            goal_localized=goal is not None,
            container_handle_localized=handle is not None,
            grasp_aligned=distance <= 0.02,
            hand_empty=closed_empty or open_empty,
            holding_object=contact and distance <= 0.03,
            target_dropped=closed_empty
            and target is not None
            and target[2] <= 0.06
            and distance <= 0.04,
            object_at_goal=open_empty
            and target is not None
            and goal is not None
            and math.dist(target, goal) <= 0.04,
            object_placed=open_empty
            and target is not None
            and (
                (
                    (
                        place_xy := _finite_coordinates(
                            observation.metadata.get("commanded_place_target_xy_m"), 2
                        )
                    )
                    is not None
                    and math.hypot(target[0] - place_xy[0], target[1] - place_xy[1]) <= 0.04
                )
                or (goal is not None and math.dist(target, goal) <= 0.04)
            ),
            table_localized=True,
            container_open=handle is not None and opened is not None,
            container_closed=handle is not None and closed is not None,
        )


@dataclass(frozen=True)
class _FrameMotion:
    key: FrameKey
    positions: dict[str, tuple[float, ...]]
    velocities: dict[str, Vec3]
    context_hash: str | None
    holding_object: bool | None
    target_dropped: bool
    online_target_bound_m_s: float


class PerceptionPipeline:
    def __init__(
        self,
        nodes: Sequence[PerceptionNode] | None = None,
        *,
        default_geometric_error_m: float = 0.0021,
        default_motion_bound_m_s: float = 0.0,
    ) -> None:
        for bound in (default_geometric_error_m, default_motion_bound_m_s):
            if not math.isfinite(bound) or bound < 0.0:
                raise ValueError("perception bounds must be finite and nonnegative")
        self._nodes = (ProprioStateNode(),) if nodes is None else tuple(nodes)
        self._geometric_error_m = default_geometric_error_m
        self._motion_bound_m_s = default_motion_bound_m_s
        self._last_frame: _FrameMotion | None = None
        self._lock = Lock()

    def reset_history(self) -> None:
        with self._lock:
            self._last_frame = None

    def process(self, observation: ObservationPayload) -> WorldState:
        key = _frame_key(observation)
        state = WorldState(
            state_id=f"world:{observation.episode_id}:{observation.observation_id}",
            clock_domain=observation.clock_domain,
            timestamp_s=key[3],
            observation_id=observation.observation_id,
            geometric_error_bound_m=self._geometric_error_m,
            motion_bound_m_s=self._motion_bound_m_s,
        )
        with self._lock:
            for node in self._nodes:
                state = node.process(observation, state)
            return self._with_bounds(observation, state, key)

    def _with_bounds(
        self, observation: ObservationPayload, state: WorldState, key: FrameKey
    ) -> WorldState:
        previous = self._last_frame
        online_rgbd = _uses_online_rgbd(observation) or (
            previous is not None
            and previous.key[:3] == key[:3]
            and previous.context_hash == observation.context_hash
        )
        context_hash = observation.context_hash if online_rgbd else None
        positions: dict[str, tuple[float, ...]] = {
            name: entity.position_m
            for name, entity in state.entities.items()
            if entity.position_m is not None
        }
        xy = state.proprio.get("estimated_target_xy")
        if (
            not online_rgbd
            and xy is not None
            and "target" in state.entities
            and "target" not in positions
        ):
            positions["target"] = xy

        velocities: dict[str, Vec3] = {}
        if previous is not None and (
            previous.key[:3] != key[:3]
            or previous.context_hash != context_hash
            or (online_rgbd and key[3] < previous.key[3])
        ):
            previous = None

        repeated = False
        if previous is not None:
            dt_s = key[3] - previous.key[3]
            minimum_dt_s = _RGBD_MIN_FRAME_INTERVAL_S if online_rgbd else 0.0
            repeated = previous.key == key or (online_rgbd and dt_s <= minimum_dt_s)
            if repeated:
                velocities = {
                    name: v for name, v in previous.velocities.items() if name in positions
                }
            elif dt_s > minimum_dt_s:
                for name, position in positions.items():
                    if online_rgbd and name != "target":
                        continue
                    old = previous.positions.get(name)
                    if old is not None and len(old) == len(position):
                        dx = (position[0] - old[0]) / dt_s
                        dy = (position[1] - old[1]) / dt_s
                        dz = (position[2] - old[2]) / dt_s if len(position) == 3 else 0.0
                        if math.isfinite(math.hypot(dx, dy, dz)):
                            velocities[name] = (dx, dy, dz)

        predicates = state.predicates
        holding = observation.active_effects.get("holding_object")
        target_dropped = False
        online_target_bound_m_s = 0.0
        if online_rgbd:
            previous_holding = previous.holding_object if previous is not None else None
            target_dropped = (
                holding is not True
                and not predicates.get("object_at_goal", False)
                and not predicates.get("object_placed", False)
                and (
                    observation.active_effects.get("target_dropped", False)
                    or (previous_holding is True and holding is False)
                    or (previous is not None and previous.target_dropped)
                )
            )
            predicates = {**predicates, "target_dropped": target_dropped}
            if holding is None:
                holding = previous_holding
            if previous is not None and "target" in velocities and holding is not True:
                if repeated:
                    online_target_bound_m_s = previous.online_target_bound_m_s
                elif previous_holding is not True:
                    # 搬起和放下的夹持位移仍记录为速度。G3 外部漂移预算来自自由物体。
                    speed = math.hypot(*velocities["target"])
                    online_target_bound_m_s = max(
                        0.0, (speed - _RGBD_SPEED_DEADBAND_M_S) * _RGBD_SPEED_MARGIN
                    )

        if previous is None or key[3] >= previous.key[3]:
            self._last_frame = _FrameMotion(
                key,
                positions,
                velocities,
                context_hash,
                holding,
                target_dropped,
                online_target_bound_m_s,
            )

        entities = {}
        geometric_error_m = max(state.geometric_error_bound_m, self._geometric_error_m)
        motion_bound_m_s = max(
            state.motion_bound_m_s, self._motion_bound_m_s, online_target_bound_m_s
        )
        for name, entity in state.entities.items():
            velocity = velocities.get(name, _ZERO_VELOCITY)
            explicit_speed = math.hypot(*entity.velocity_m_s)
            speed = math.hypot(*velocity)
            if speed > explicit_speed:
                entity = entity.model_copy(update={"velocity_m_s": velocity})
            entities[name] = entity
            if name in positions:
                geometric_error_m = max(geometric_error_m, entity.position_uncertainty_m)
            motion_bound_m_s = max(motion_bound_m_s, explicit_speed)
            if not online_rgbd:
                motion_bound_m_s = max(motion_bound_m_s, speed)
        return state.model_copy(
            update={
                "entities": entities,
                "predicates": predicates,
                "geometric_error_bound_m": geometric_error_m,
                "motion_bound_m_s": motion_bound_m_s,
            }
        )


class _VisualEntity(BaseModel):
    entity_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    bbox_2d: tuple[StrictInt, StrictInt, StrictInt, StrictInt] | None = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class _VisualScene(BaseModel):
    entities: Annotated[list[_VisualEntity], Field(max_length=128)] = Field(default_factory=list)
    predicates: dict[str, StrictBool] = Field(default_factory=dict)


class EdgeVLMSceneNode(PerceptionNode):
    """Ask an edge VLM in the background and merge results for the matching camera frame."""

    def __init__(self, gateway: ModelGateway, *, retry_interval_s: float = 1.0) -> None:
        if not math.isfinite(retry_interval_s) or retry_interval_s < 0:
            raise ValueError("retry_interval_s must be finite and nonnegative")
        self._gateway = gateway
        self._retry_interval_s = retry_interval_s
        self._retry_after_s = 0.0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-vlm-scene")
        self._pending: tuple[FrameKey, Future[SceneGraph]] | None = None
        self._last_result: tuple[FrameKey, SceneGraph] | None = None
        self._closed = False
        self._lock = Lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close(wait=True)

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait)

    def process(self, observation: ObservationPayload, state: WorldState) -> WorldState:
        camera = next((frame for frame in observation.cameras if frame.rgb_png_base64), None)
        if camera is None or not _vision_valid(observation):
            return state
        key = _frame_key(observation)
        with self._lock:
            if self._pending is not None:
                frame_key, future = self._pending
                if future.done():
                    self._pending = None
                    try:
                        self._last_result = (frame_key, future.result())
                    except (ModelUnavailableError, ValueError):
                        self._retry_after_s = time.monotonic() + self._retry_interval_s
            if self._last_result is not None and self._last_result[0] == key:
                scene = self._last_result[1]
                return state.model_copy(
                    update={
                        "entities": {**scene.entities, **state.entities},
                        "predicates": {**scene.predicates, **state.predicates},
                    }
                )
            if (
                not self._closed
                and self._pending is None
                and time.monotonic() >= self._retry_after_s
            ):
                self._pending = (
                    key,
                    self._executor.submit(self._describe, camera, state.timestamp_s),
                )
        return state

    def _describe(self, camera: CameraFramePayload, timestamp_s: float) -> SceneGraph:
        prompt = (
            "Describe visible objects and scene predicates. Return only JSON with "
            'entities (array of {"entity_id": str, "label": str, "bbox_2d": '
            '[x_min, y_min, x_max, y_max] in pixels or null, "confidence": 0..1}) and '
            "predicates (object of named booleans). Include only visually observable facts."
        )
        response = self._gateway.complete_edge(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{camera.rgb_png_base64}",
                            },
                        },
                    ],
                }
            ]
        )
        result = _VisualScene.model_validate_json(response.text)
        entities = {}
        for entity in result.entities:
            if entity.bbox_2d is not None:
                left, top, right, bottom = entity.bbox_2d
                if not (0 <= left < right <= camera.width and 0 <= top < bottom <= camera.height):
                    continue
            entities[entity.entity_id] = EntityState(
                **entity.model_dump(),
                observed_at_s=timestamp_s,
                source_camera=camera.camera_id,
            )
        return SceneGraph(entities=entities, predicates=result.predicates)
