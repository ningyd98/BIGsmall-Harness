"""Exercise Studio wrist polling during motion without a GPU or listening server."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bigsmall_harness.schemas import ActionPayload, ObservationPayload, StepFeedback
from bigsmall_harness.schemas.models import WristWrench
from bigsmall_harness.studio.v13_console import register_v13_routes

mujoco = pytest.importorskip("mujoco")

from bigsmall_harness.envs.generalized_mujoco import adapter as adapter_module  # noqa: E402
from bigsmall_harness.envs.generalized_mujoco.runtime import SceneRuntime  # noqa: E402
from bigsmall_harness.envs.generalized_mujoco.scene_builder import build_scene  # noqa: E402

_ZERO = (0.0,) * 6
_LEFT = (1.0, -2.0, 3.0, -4.0, 5.0, 6.0)
_RIGHT = (-7.0, 8.0, 9.0, 0.1, -0.2, 0.3)


def test_poll_observes_two_arms_before_motion_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    first_sample = threading.Event()
    resume = threading.Event()
    second_sample = threading.Event()
    release = threading.Event()

    class DelayedAdapter:
        def __init__(self, **_: Any) -> None:
            self.thread = threading.get_ident()
            self.observer: Callable[[float, WristWrench, WristWrench | None], None] | None = None

        def _observation(
            self, time_s: float, *, left: WristWrench, right: WristWrench
        ) -> ObservationPayload:
            return ObservationPayload(
                observation_id="wrist-test-frame",
                episode_id=self.episode_id,
                step_index=int(time_s > 0),
                sim_time_s=time_s,
                wall_time_s=0.0,
                context_hash="wrist-test",
                metadata={"scene_id": "S-D1"},
                wrist_wrench_nm=left,
                secondary_wrist_wrench_nm=right,
            )

        def start_episode(self, *, episode_id: str, **_: Any) -> ObservationPayload:
            self.episode_id = episode_id
            return self._observation(0.0, left=_ZERO, right=_ZERO)

        def set_wrist_telemetry_observer(
            self, observer: Callable[[float, WristWrench, WristWrench | None], None]
        ) -> None:
            assert threading.get_ident() == self.thread
            self.observer = observer

        def step(self, action: ActionPayload) -> StepFeedback:
            assert threading.get_ident() == self.thread
            if action.skill_name == "FAIL":
                raise ValueError("simulated skill exception")
            if self.observer is not None:
                self.observer(0.10, _LEFT, _RIGHT)
            first_sample.set()
            assert resume.wait(5)
            if self.observer is not None:
                self.observer(0.20, _RIGHT, _LEFT)
            second_sample.set()
            assert release.wait(5)
            return StepFeedback(
                accepted=True,
                sim_time_s=0.25,
                observation=self._observation(0.25, left=_RIGHT, right=_LEFT),
            )

        def close(self) -> None:
            assert threading.get_ident() == self.thread

    monkeypatch.setattr(adapter_module, "GeneralizedMujocoAdapter", DelayedAdapter)
    app = FastAPI()
    console = register_v13_routes(app)
    telemetry = "/api/v13/wrist-telemetry"

    try:
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as requests:
            inactive = client.get(telemetry).raise_for_status().json()
            assert inactive == {
                "episode_id": None,
                "sim_time_s": None,
                "running_skill": None,
                "wrist_wrench_nm": None,
                "secondary_wrist_wrench_nm": None,
            }
            reset = client.post("/api/v13/reset", json={"scene_id": "S-D1"})
            episode = reset.raise_for_status().json()["episode_id"]
            action = requests.submit(client.post, "/api/v13/step", json={"skill": "PICK_DUAL"})
            try:
                assert first_sample.wait(3)
                before = requests.submit(client.get, telemetry).result(timeout=2)
                assert before.raise_for_status().json() == {
                    "episode_id": episode,
                    "sim_time_s": 0.10,
                    "running_skill": "PICK_DUAL",
                    "wrist_wrench_nm": list(_LEFT),
                    "secondary_wrist_wrench_nm": list(_RIGHT),
                }
                assert before.headers["cache-control"] == "no-store"
                assert not action.done()
                resume.set()
                assert second_sample.wait(3)
                second = requests.submit(client.get, telemetry).result(timeout=2)
                assert second.raise_for_status().json()["sim_time_s"] == 0.20
                assert second.json()["wrist_wrench_nm"] == list(_RIGHT)
                assert second.json()["secondary_wrist_wrench_nm"] == list(_LEFT)
                assert not action.done()
            finally:
                resume.set()
                release.set()
            action.result(timeout=3).raise_for_status()
            idle = client.get(telemetry).raise_for_status().json()
            assert idle["running_skill"] is None
            assert idle["sim_time_s"] == 0.25
            assert client.post("/api/v13/step", json={"skill": "FAIL"}).status_code == 500
            assert client.get(telemetry).raise_for_status().json() == idle
    finally:
        console.close()


def test_observer_samples_real_filtered_wrenches_at_physics_cadence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoRenderer:
        def disable_depth_rendering(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(mujoco, "Renderer", lambda *_args, **_kwargs: NoRenderer())
    runtime = SceneRuntime(build_scene("S-D1", 2026128700))
    samples: list[tuple[float, WristWrench, WristWrench | None]] = []
    try:

        def receive(sim_time_s: float, left: WristWrench, right: WristWrench | None) -> None:
            assert left == runtime.wrist_wrench("left")
            assert right == runtime.wrist_wrench("right")
            samples.append((sim_time_s, left, right))

        runtime.set_wrist_telemetry_observer(receive)
        runtime.data.xfrc_applied[runtime.model.body("right_hand").id] = (0, 0, 10.0, 0, 1.5, 0)
        timestep = float(runtime.model.opt.timestep)
        start = runtime.mj_step_count
        runtime.step_physics(1)
        assert runtime.mj_step_count == start + 1
        interval = 0.05
        runtime.step_physics(2 * round(interval / timestep))
        assert len(samples) == 3
        for first, second in zip(samples, samples[1:], strict=False):
            assert second[0] - first[0] == pytest.approx(interval, abs=timestep / 2)
        assert samples[-1][2] is not None
        assert math.hypot(*samples[-1][2][:3]) > math.hypot(*samples[-1][1][:3])
        runtime.set_wrist_telemetry_observer(None)
        runtime.step_physics(round(interval / timestep))
        assert len(samples) == 3
    finally:
        runtime.close()


def test_cup_shift_cannot_be_queued_after_pour_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    class CompletedPourAdapter:
        def query(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError(
                f"Already completed pour reached the fault mutator: {name}, {payload}"
            )

        def close(self) -> None:
            pass

    app = FastAPI()
    console = register_v13_routes(app)
    monkeypatch.setattr(console, "_adapter", CompletedPourAdapter())
    monkeypatch.setattr(
        console,
        "_observation",
        ObservationPayload(
            observation_id="pour-finished",
            episode_id="pour-episode",
            step_index=3,
            sim_time_s=1.0,
            wall_time_s=0.0,
            context_hash="pour",
            active_effects={"pour_liquid_completed": True},
            metadata={"scene_id": "S-F2"},
        ),
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            result = client.post("/api/v13/fault", json={"fault_type": "CUP_SHIFT"})
            assert result.status_code == 409
            assert result.json()["detail"] == "倒水已完成，无法预约移杯故障"
    finally:
        console.close()
