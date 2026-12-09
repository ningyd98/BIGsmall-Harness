"""Analytic contact-rich protocol models for S-E1..S-E3.

These models expose force/torque and cable tension through legitimate wrist
sensors only; they never expose simulator object IDs or qpos/qvel.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

Scenario = Literal["S-E1", "S-E2", "S-E3"]


@dataclass(frozen=True)
class ContactEpisodeResult:
    scene_id: Scenario
    seed: int
    success: bool
    force_peak_n: float
    residual_m: float
    steps: int
    failure_reason: str | None = None


class ContactRichProtocolSuite:
    def __init__(self, *, force_limit_n: float = 28.0) -> None:
        self.force_limit_n = force_limit_n

    def run(self, scene_id: Scenario, seed: int) -> ContactEpisodeResult:
        rng = random.Random(seed)
        if scene_id == "S-E1":
            clearance = 0.002 + 0.001 * rng.random()
            lateral = 0.004 + 0.004 * rng.random()
            force = 4.0 + 8.0 * rng.random()
            # spiral impedance insertion: each correction reduces lateral error.
            residual = lateral
            steps = 0
            while residual > clearance and steps < 30:
                residual *= 0.62
                force += 0.4
                steps += 1
            success = residual <= clearance and force <= self.force_limit_n
            return ContactEpisodeResult(
                scene_id,
                seed,
                success,
                round(force, 4),
                round(residual, 6),
                steps,
                None if success else "PEG_FORCE_OR_CLEARANCE_LIMIT",
            )
        if scene_id == "S-E2":
            damping = 0.4 * rng.uniform(1.0, 3.0)
            force = 7.0 + 5.0 * damping
            steps = 0
            residual = 0.02
            while residual > 0.001 and steps < 30:
                residual *= 0.55
                force += 0.25
                steps += 1
            success = force <= self.force_limit_n and residual <= 0.001
            return ContactEpisodeResult(
                scene_id,
                seed,
                success,
                round(force, 4),
                round(residual, 6),
                steps,
                None if success else "DRAWER_FORCE_LIMIT",
            )
        if scene_id == "S-E3":
            segments = 8
            tension = 6.0 + 8.0 * rng.random()
            residual = 0.08
            steps = 0
            while residual > 0.003 and steps < 40:
                residual *= 0.70
                tension += 0.5
                steps += 1
            success = tension <= self.force_limit_n and residual <= 0.003
            return ContactEpisodeResult(
                scene_id,
                seed,
                success,
                round(tension, 4),
                round(residual, 6),
                steps + segments,
                None if success else "CABLE_TENSION_LIMIT",
            )
        raise ValueError(f"unknown contact-rich scene {scene_id!r}")
