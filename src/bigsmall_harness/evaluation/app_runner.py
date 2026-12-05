"""EmbodiedApp 与矩阵评测的桥接层（v1.1 运行时 → v1.3 全分母结果）。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bigsmall_harness.app import EmbodiedApp
from bigsmall_harness.app.mission import MissionRecord
from bigsmall_harness.envs.base import OfflineEvaluation
from bigsmall_harness.evaluation.plan_evaluator import PlanStepRecord, evaluate_plan
from bigsmall_harness.schemas.evaluation_metrics import EpisodeMetrics
from bigsmall_harness.schemas.models import EpisodeResultV1, ProvenanceRecord


@dataclass(frozen=True)
class AppCaseResult:
    case_id: str
    task_id: str
    seed: int
    mission: MissionRecord
    offline: OfflineEvaluation
    metrics: EpisodeMetrics


class AppBenchmarkBridge:
    """把一个已启动的 ``EmbodiedApp`` 当作可重复评测的矩阵执行单元。"""

    def __init__(self, app: EmbodiedApp, *, timeout_s: float = 120.0) -> None:
        self._app = app
        self._timeout_s = timeout_s
        self._started = False

    def open(self) -> None:
        if not self._started:
            self._app.start()
            self._started = True

    def close(self) -> None:
        if self._started:
            self._app.stop()
            self._started = False

    def __enter__(self) -> AppBenchmarkBridge:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def run_case(
        self,
        *,
        case_id: str,
        task_id: str,
        seed: int,
        instruction: str,
        episode_id: str | None = None,
    ) -> AppCaseResult:
        self.open()
        started = time.monotonic()
        episode = episode_id or f"app-{case_id}"
        observation = self._app.driver.start_benchmark_episode(
            task_id=task_id, seed=seed, episode_id=episode
        )
        self._app.motion.reset_scene_observation(observation, seed)
        mission = self._app.submit_mission(instruction)
        record = self._app.missions.wait(mission.mission_id, self._timeout_s)
        offline = self._stop_episode()
        wall_s = time.monotonic() - started
        state = self._app.motion.metrics()
        safety_violation = bool(offline.safety_violation)
        metrics = EpisodeMetrics(
            case_id=case_id,
            scene_id=task_id,
            seed=seed,
            arm_mode="dual" if task_id.startswith("S-D") else "single",
            outcome=(
                "SAFE_STOP"
                if safety_violation
                else ("SUCCESS" if offline.physical_success else "FAILURE")
            ),
            physical_success=offline.physical_success,
            task_score=max(0.0, float(offline.score)),
            hard_safety_violations=int(safety_violation),
            collisions=int(offline.native_metrics.get("collisions", 0)),
            completed_resubmissions=int(state.get("g4", {}).get("completed_resubmissions", 0)),
            gate_rejections=int(state.get("g3_rejections", 0)),
            local_recoveries=int(state.get("g4", {}).get("local_recoveries", 0)),
            sim_duration_s=float(offline.native_metrics.get("sim_time_s", 0.0)),
            wall_duration_s=round(wall_s, 6),
            cloud_requests=int(state.get("scheduler", {}).get("cloud_calls", 0)),
            edge_requests=int(state.get("scheduler", {}).get("edge_calls", 0)),
            failure_reason=offline.failure_reason,
        )
        plan_steps = tuple(
            PlanStepRecord(
                step_id=str(step.get("step_id", f"step-{index}")),
                status=str(step.get("status", "FAILED")),
                duration_s=float(step.get("duration_s", 0.0)),
                irreversible=bool(step.get("irreversible", False)),
                resubmitted=bool(step.get("resubmitted", False)),
                effects_verified=str(step.get("status", "")) == "SUCCEEDED",
                recovery_s=float(step.get("recovery_s", 0.0)),
            )
            for index, step in enumerate(record.steps)
        )
        if not plan_steps:
            plan_steps = (
                PlanStepRecord(
                    step_id="episode",
                    status="SUCCEEDED" if offline.physical_success else "FAILED",
                    effects_verified=offline.physical_success,
                ),
            )
        plan = evaluate_plan(
            plan_id=case_id,
            steps=plan_steps,
            physical_success=offline.physical_success,
            completed_resubmissions=metrics.completed_resubmissions,
        )
        metrics = metrics.model_copy(update={"task_score": plan.rsr})
        return AppCaseResult(case_id, task_id, seed, record, offline, metrics)

    def _stop_episode(self) -> OfflineEvaluation:
        finish = getattr(self._app.driver, "_finish_benchmark_episode", None)
        if finish is None:
            return OfflineEvaluation(
                physical_success=False,
                score=0.0,
                failure_reason="DRIVER_OFFLINE_EVALUATION_UNAVAILABLE",
            )
        result: OfflineEvaluation = finish()
        return result


class MatrixRunner:
    """跨 app 案例的轻量矩阵执行器；真实云端矩阵仍由 HarnessEvalRunner 承担。"""

    def __init__(self, bridge: AppBenchmarkBridge) -> None:
        self._bridge = bridge

    def run_cases(
        self,
        cases: list[dict[str, Any]],
        *,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        results: list[AppCaseResult] = []
        for case in cases:
            results.append(
                self._bridge.run_case(
                    case_id=str(case["case_id"]),
                    task_id=str(case["task_id"]),
                    seed=int(case["seed"]),
                    instruction=str(case["instruction"]),
                )
            )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "cases.json").write_text(
                json.dumps(
                    [
                        {
                            "case_id": result.case_id,
                            "task_id": result.task_id,
                            "seed": result.seed,
                            "mission": result.mission.model_dump(mode="json"),
                            "offline": {
                                "physical_success": result.offline.physical_success,
                                "score": result.offline.score,
                                "safety_violation": result.offline.safety_violation,
                                "native_metrics": result.offline.native_metrics,
                            },
                            "metrics": result.metrics.model_dump(mode="json"),
                        }
                        for result in results
                    ],
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        total = len(results)
        successes = sum(1 for result in results if result.offline.physical_success)
        return {
            "total_cases": total,
            "succeeded_cases": successes,
            "success_rate": round(successes / total, 6) if total else 0.0,
            "mean_rsr": (
                round(sum(result.metrics.task_score for result in results) / total, 6)
                if total
                else 0.0
            ),
            "cases": [
                {
                    "case_id": result.case_id,
                    "task_id": result.task_id,
                    "seed": result.seed,
                    "status": result.mission.status,
                    "physical_success": result.offline.physical_success,
                    "rsr": result.metrics.task_score,
                }
                for result in results
            ],
        }


def episode_result_from_app(
    result: AppCaseResult,
    *,
    run_id: str,
    provenance: ProvenanceRecord,
) -> EpisodeResultV1:
    """把 app 级结果映射为可进入既有矩阵报表的统一记录。"""
    offline = result.offline
    return EpisodeResultV1(
        run_id=run_id,
        case_id=result.case_id,
        benchmark=provenance.benchmark,
        task_id=result.task_id,
        seed=result.seed,
        status=(
            "SAFE_STOPPED"
            if offline.safety_violation
            else ("COMPLETED" if offline.physical_success else "FAILED")
        ),
        physical_success=offline.physical_success,
        online_reported_complete=result.mission.status == "SUCCEEDED",
        score=max(0.0, result.metrics.task_score),
        safety_violation=offline.safety_violation,
        completed_resubmissions=result.metrics.completed_resubmissions,
        steps_executed=len(result.mission.steps),
        sim_duration_s=result.metrics.sim_duration_s,
        wall_duration_s=result.metrics.wall_duration_s,
        cloud_requests=result.metrics.cloud_requests,
        edge_requests=result.metrics.edge_requests,
        gate_rejections=result.metrics.gate_rejections,
        local_recoveries=result.metrics.local_recoveries,
        failure_reason=offline.failure_reason,
        provenance=provenance,
        native_metrics={
            **offline.native_metrics,
            "collisions": result.metrics.collisions,
            "hard_safety_violations": result.metrics.hard_safety_violations,
        },
    )
