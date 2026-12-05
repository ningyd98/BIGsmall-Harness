"""仿真、墙上时间与单调实时时钟的隔离契约。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal

ClockDomain = Literal["WALL_TIME_V1", "SIM_TIME_V1", "MONO_REALTIME_V1"]
SIM_EPOCH_UTC = datetime(2026, 1, 1, tzinfo=UTC)


class RealtimeClock:
    """以单调时间做比较，仅在写入时间戳时使用固定 UTC 锚点。"""

    domain: ClockDomain = "MONO_REALTIME_V1"

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        utc_anchor: datetime | None = None,
    ) -> None:
        self._monotonic = monotonic
        self._anchor_s = self._monotonic()
        anchor = utc_anchor if utc_anchor is not None else datetime.now(UTC)
        if anchor.utcoffset() is None:
            raise ValueError("UTC 锚点需要带时区的时间戳")
        self._anchor_utc = anchor.astimezone(UTC)

    def now_s(self) -> float:
        return self._monotonic()

    def to_utc(self, monotonic_s: float) -> datetime:
        return self._anchor_utc + timedelta(seconds=monotonic_s - self._anchor_s)

    def now_utc(self) -> datetime:
        return self.to_utc(self.now_s())


def ensure_hardware_clock_domain(clock_domain: ClockDomain) -> None:
    if clock_domain != "MONO_REALTIME_V1":
        raise ValueError(f"真机需要 MONO_REALTIME_V1，收到 {clock_domain}")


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
