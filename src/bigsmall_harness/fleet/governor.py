"""Fleet API budget and VRAM watermark governor."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FleetBudgetGovernor:
    hourly_cap_usd: float
    daily_cap_usd: float
    vram_high_watermark_gb: float = 14.0
    hourly_spent: float = 0.0
    daily_spent: float = 0.0
    cloud_calls: int = 0
    local_degraded: int = 0
    events: list[str] = field(default_factory=list)

    def can_cloud(self, *, vram_used_gb: float, risk: str = "normal") -> bool:
        if risk == "recovery":
            return self.daily_spent < self.daily_cap_usd
        if vram_used_gb >= self.vram_high_watermark_gb:
            self.events.append("vram_watermark_degrade_local")
            self.local_degraded += 1
            return False
        if self.hourly_spent >= self.hourly_cap_usd or self.daily_spent >= self.daily_cap_usd:
            self.events.append("budget_circuit_breaker_degrade_local")
            self.local_degraded += 1
            return False
        return True

    def charge(self, *, cost_usd: float) -> None:
        self.hourly_spent += max(0.0, cost_usd)
        self.daily_spent += max(0.0, cost_usd)
        self.cloud_calls += 1
