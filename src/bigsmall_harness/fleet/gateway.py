"""Fleet gateway combining scheduler, semantic cache, and budget governor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bigsmall_harness.fleet.cache import SemanticPlanCache
from bigsmall_harness.fleet.governor import FleetBudgetGovernor
from bigsmall_harness.fleet.scheduler import FleetScheduler, FleetTask, RobotSlot, ScheduledTask


@dataclass(frozen=True)
class FleetDecision:
    task: str
    robot: str
    tier: str
    cache_hit: bool
    plan: str | None
    reason: str


class FleetGateway:
    def __init__(
        self,
        *,
        robots: int,
        hourly_cap_usd: float = 3.0,
        daily_cap_usd: float = 25.0,
        edge_vram_budget_gb: float = 16.0,
        cloud_concurrency: int = 2,
    ) -> None:
        self.robots = robots
        slots = [RobotSlot(f"robot-{index:02d}", vram_gb=6.5) for index in range(1, robots + 1)]
        self.scheduler = FleetScheduler(
            slots, edge_vram_budget_gb=edge_vram_budget_gb, cloud_concurrency=cloud_concurrency
        )
        self.cache = SemanticPlanCache()
        self.governor = FleetBudgetGovernor(
            hourly_cap_usd=hourly_cap_usd,
            daily_cap_usd=daily_cap_usd,
            vram_high_watermark_gb=edge_vram_budget_gb * 0.875,
        )

    def submit(
        self,
        *,
        task_id: str,
        robot_id: str,
        urgency: float,
        complexity: float,
        instruction: str,
        scene_signature: str,
        risk: str = "normal",
    ) -> FleetDecision:
        task = FleetTask(
            task_id=task_id,
            robot_id=robot_id,
            urgency=urgency,
            complexity=complexity,
            estimated_duration_s=1.0,
            risk=risk,
            plan_signature=scene_signature,
        )
        self.scheduler.enqueue(task)
        scheduled = self.scheduler.schedule(cloud_active=0)
        item = next((entry for entry in scheduled if entry.task_id == task_id), None)
        if item is None:
            return FleetDecision(task_id, robot_id, "queued", False, None, "waiting")
        cached = self.cache.get(scene_signature=scene_signature, instruction=instruction)
        if cached is not None:
            return FleetDecision(task_id, robot_id, "local", True, cached, "semantic_cache_hit")
        vram = 6.5 if item.tier == "local" else 0.0
        if item.tier == "cloud" and not self.governor.can_cloud(vram_used_gb=vram, risk=risk):
            item = ScheduledTask(task_id, robot_id, "local", "budget_governor", item.waited_s)
        plan = f"plan:{scene_signature}:{item.tier}"
        self.cache.put(scene_signature=scene_signature, instruction=instruction, plan=plan)
        return FleetDecision(task_id, robot_id, item.tier, False, plan, item.reason)

    def metrics(self) -> dict[str, Any]:
        return {
            "robots": self.robots,
            "cache_hit_rate": round(self.cache.hit_rate, 6),
            "cloud_calls": self.governor.cloud_calls,
            "local_degraded": self.governor.local_degraded,
            "hourly_spent": round(self.governor.hourly_spent, 6),
            "daily_spent": round(self.governor.daily_spent, 6),
        }
