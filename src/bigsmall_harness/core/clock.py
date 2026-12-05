"""Non-pausing simulation clock domain contracts (BIGsmall Decision A: SIM_TIME_V1)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Literal

ClockDomain = Literal["WALL_TIME_V1", "SIM_TIME_V1"]
SIM_EPOCH_UTC = datetime(2026, 1, 1, tzinfo=UTC)


def ensure_same_clock_domain(expected: ClockDomain, actual: ClockDomain) -> None:
    if expected != actual:
        raise ValueError(f"CLOCK_DOMAIN_MISMATCH: expected={expected} actual={actual}")


def reject_sim_time_on_real_robot(clock_domain: ClockDomain) -> None:
    if clock_domain == "SIM_TIME_V1":
        raise ValueError("SIM_TIME_V1 is forbidden on real robot entry points")


def sim_time_to_utc(sim_time_s: float) -> datetime:
    if not math.isfinite(sim_time_s) or sim_time_s < 0:
        raise ValueError(f"finite nonnegative sim_time_s required, got {sim_time_s!r}")
    return SIM_EPOCH_UTC + timedelta(seconds=float(sim_time_s))
