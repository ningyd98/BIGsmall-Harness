"""Benchmark-neutral EmbodiedAgent orchestrating Planner, Context, Toolkit, and Middlewares."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from bigsmall_harness.middleware import (
    ActionContext,
    ConsistencyGateMiddleware,
    EffectRecoveryMiddleware,
    MiddlewarePipeline,
    SafetyShieldMiddleware,
    WorldClockMiddleware,
)
from bigsmall_harness.protocols.transport import BenchmarkClient
from bigsmall_harness.runtime.context_engine import ContextEngine, TurnRecord
from bigsmall_harness.runtime.planners import BasePlanner, EdgeFeedbackVerifier
from bigsmall_harness.schemas import (
    ActionPayload,
    EpisodeResultV1,
    ProvenanceRecord,
)
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS
from bigsmall_harness.tools import SafeCodeSandbox, Toolkit


@dataclass(frozen=True)
class AgentRunConfig:
    agent_id: str = "bigsmall-agent-v1"
    max_turns: int = 20
    keep_recent_turns: int = 4
    max_summary_chars: int = 4000
    compression_enabled: bool = True
    enable_edge_feedback: bool = True
    replan_on_failure: bool = False
    local_recovery_enabled: bool = True
    recovery_deadline_sim_s: float = 120.0
    icl_context: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class EmbodiedAgent:
    """Runs a complete closed-loop episode against any isolated BenchmarkClient."""

    def __init__(
        self,
        *,
        planner: BasePlanner,
        pipeline: MiddlewarePipeline | None = None,
        toolkit: Toolkit | None = None,
        config: AgentRunConfig | None = None,
        feedback_verifier: EdgeFeedbackVerifier | None = None,
        code_sandbox: SafeCodeSandbox | None = None,
    ) -> None:
        self._planner = planner
        self._pipeline = pipeline or MiddlewarePipeline()
        self._toolkit = toolkit or Toolkit()
        self._config = config or AgentRunConfig()
        self._feedback = feedback_verifier or EdgeFeedbackVerifier()
        self._sandbox = code_sandbox or SafeCodeSandbox()

    def _find_middleware(self, cls: type[Any]) -> Any | None:
        for mw in self._pipeline.middlewares:
            if isinstance(mw, cls):
                return mw
        return None

    def run_episode(
        self,
        *,
        client: BenchmarkClient,
        run_id: str,
        case_id: str,
        task_id: str,
        seed: int,
        instruction: str,
        provenance: ProvenanceRecord,
        trace_dir: Path | None = None,
    ) -> EpisodeResultV1:
        t_wall0 = time.monotonic()
        episode_id = f"{run_id}-{case_id}"
        obs = client.start_episode(task_id=task_id, seed=seed, episode_id=episode_id)
        context_engine = ContextEngine(
            keep_recent_turns=self._config.keep_recent_turns,
            max_summary_chars=self._config.max_summary_chars,
            compression_enabled=self._config.compression_enabled,
        )
        world_clock: WorldClockMiddleware | None = self._find_middleware(WorldClockMiddleware)
        gate_mw: ConsistencyGateMiddleware | None = self._find_middleware(ConsistencyGateMiddleware)
        recovery_mw: EffectRecoveryMiddleware | None = self._find_middleware(
            EffectRecoveryMiddleware
        )
        shield_mw: SafetyShieldMiddleware | None = self._find_middleware(SafetyShieldMiddleware)

        trace_events: list[dict[str, Any]] = []
        cloud_requests = 0
        edge_requests = 0
        prompt_tokens = 0
        completion_tokens = 0
        cloud_wall_s = 0.0
        edge_wall_s = 0.0
        planner_edge_requests = 0
        app_bytes = 0
        steps_executed = 0
        parse_errors = 0
        online_reported_complete = False
        safe_stopped = False
        failure_reason: str | None = None
        local_retries_used = 0
        planner_source: str | None = None
        adaptive_turns: list[dict[str, Any]] = []
        images_sent_count = 0
        moka_overlay_applied = False
        camera_ids_used: list[str] = []
        agent_local_recoveries = 0
        replan_events = 0
        completed_steps: list[dict[str, object]] = []
        everyday = task_id in EVERYDAY_SCENE_IDS

        for turn_idx in range(self._config.max_turns):
            source_obs = obs
            prompt_history = context_engine.render_prompt_history()
            prompt_history["completed_steps"] = list(completed_steps)
            prompt_history["active_effects"] = dict(obs.active_effects)
            proposal = self._planner.propose(
                instruction=instruction,
                observation=source_obs,
                history=prompt_history,
                step_index=turn_idx,
                icl_context=self._config.icl_context,
            )
            prompt_tokens += proposal.prompt_tokens
            completion_tokens += proposal.completion_tokens
            app_bytes += proposal.sent_bytes + proposal.received_bytes
            edge_plan = bool(proposal.metadata.get("edge_model_call"))
            if everyday:
                cloud_calls = int(
                    proposal.metadata.get("cloud_model_calls", proposal.is_cloud_call)
                )
                edge_calls = int(proposal.metadata.get("edge_model_calls", edge_plan))
                cloud_requests += cloud_calls
                planner_edge_requests += edge_calls
                cloud_wall_s += float(
                    proposal.metadata.get(
                        "cloud_inference_wall_s", proposal.wall_latency_s if cloud_calls else 0.0
                    )
                )
                edge_wall_s += float(
                    proposal.metadata.get(
                        "edge_inference_wall_s", proposal.wall_latency_s if edge_calls else 0.0
                    )
                )
                edge_plan = edge_calls > 0
                tier = proposal.metadata.get("adaptive_tier")
                if (
                    isinstance(tier, str)
                    and tier in {"local", "cloud"}
                    and (edge_calls or cloud_calls)
                ):
                    adaptive_turns.append(
                        {
                            "turn": turn_idx,
                            "tier": tier,
                            "reason": proposal.metadata.get("adaptive_reason"),
                            "escalated": proposal.metadata.get("adaptive_escalated", False),
                            "cloud_requests": cloud_calls,
                            "edge_requests": edge_calls,
                        }
                    )
            elif proposal.is_cloud_call:
                cloud_requests += 1
                cloud_wall_s += max(0.0, proposal.wall_latency_s)
            elif edge_plan:
                planner_edge_requests += 1
                edge_wall_s += max(0.0, proposal.wall_latency_s)
            if everyday:
                parse_errors += int(proposal.metadata.get("parse_error_count", 0))
            elif proposal.metadata.get("parse_error"):
                parse_errors += 1
            source = proposal.metadata.get("planner_source")
            if isinstance(source, str) and source:
                planner_source = source
            if proposal.metadata.get("vision_call"):
                images_sent_count += int(proposal.metadata.get("images_sent_count", 0))
                moka_overlay_applied = moka_overlay_applied or bool(
                    proposal.metadata.get("moka_overlay_applied", False)
                )
                for camera_id in proposal.metadata.get("camera_ids_used", []):
                    if camera_id not in camera_ids_used:
                        camera_ids_used.append(str(camera_id))

            if everyday and (evidence := proposal.metadata.get("alignment_argument_evidence")):
                trace_events.append(
                    {
                        "turn": turn_idx,
                        "sim_time_s": obs.sim_time_s,
                        "event": "alignment_argument_evidence",
                        "attempts": evidence,
                    }
                )

            wait_info: dict[str, Any] = {}
            if world_clock is not None and (proposal.is_cloud_call or (everyday and edge_plan)):
                accounting, refreshed = world_clock.advance_for_remote_call(
                    client,
                    episode_id=episode_id,
                    sent_bytes=proposal.sent_bytes,
                    received_bytes=proposal.received_bytes,
                    inference_wall_s=proposal.wall_latency_s,
                )
                wait_info = {
                    "network_wait_s": accounting.network_wait_s,
                    "inference_wait_s": accounting.inference_wait_s,
                    "total_hold_s": accounting.total_hold_s,
                    "dropped": accounting.dropped,
                }
                if refreshed is not None:
                    obs = refreshed
                if accounting.env_done:
                    trace_events.append(
                        {
                            "turn": turn_idx,
                            "sim_time_s": obs.sim_time_s,
                            "event": "world_clock_horizon",
                            "wait": wait_info,
                        }
                    )
                    failure_reason = "WORLD_CLOCK_HORIZON_EXCEEDED"
                    break
                if accounting.dropped:
                    trace_events.append(
                        {
                            "turn": turn_idx,
                            "sim_time_s": obs.sim_time_s,
                            "event": "network_drop",
                            "wait": wait_info,
                        }
                    )
                    context_engine.append(
                        TurnRecord(
                            turn_index=turn_idx,
                            sim_time_s=obs.sim_time_s,
                            action_summary="cloud_request"
                            if proposal.is_cloud_call
                            else "edge_request",
                            feedback_summary=accounting.drop_reason or "network_drop",
                            accepted=False,
                            middleware_outcomes=("NETWORK_DROP",),
                        )
                    )
                    continue

            action = proposal.action
            if action.kind == "code_as_policy" and action.code_source:
                sb_res = self._sandbox.execute(
                    action.code_source,
                    context={"tcp_pose": list(obs.tcp_pose), "metadata": obs.metadata},
                )
                if not sb_res.ok:
                    trace_events.append(
                        {
                            "turn": turn_idx,
                            "sim_time_s": obs.sim_time_s,
                            "event": "sandbox_rejected",
                            "error": sb_res.error,
                        }
                    )
                    context_engine.append(
                        TurnRecord(
                            turn_index=turn_idx,
                            sim_time_s=obs.sim_time_s,
                            action_summary="code_as_policy",
                            feedback_summary=sb_res.error or "sandbox_rejected",
                            accepted=False,
                            middleware_outcomes=("SANDBOX_REJECT",),
                        )
                    )
                    continue
                if sb_res.waypoints:
                    action = ActionPayload(
                        **{
                            **action.model_dump(),
                            "kind": "eef_pose",
                            "target_pose": sb_res.waypoints[0],
                            "chunk": tuple({"target_pose": list(pt)} for pt in sb_res.waypoints),
                        }
                    )

            if action.kind == "stop":
                online_reported_complete = not bool(proposal.metadata.get("planner_failed"))
                if not online_reported_complete:
                    failure_reason = str(proposal.metadata.get("parse_error") or "PLAN_REJECTED")
                trace_events.append(
                    {
                        "turn": turn_idx,
                        "sim_time_s": obs.sim_time_s,
                        "event": "agent_stop",
                        "rationale": proposal.rationale,
                        "wait": wait_info,
                    }
                )
                break

            ctx = ActionContext(
                episode_id=episode_id,
                task_id=task_id,
                observation=obs,
                source_observation=source_obs,
                action=action,
                cloud_requests_used=cloud_requests,
                edge_requests_used=edge_requests,
                tokens_used=prompt_tokens + completion_tokens,
                local_retries_used=local_retries_used,
                recovery_deadline_sim_s=self._config.recovery_deadline_sim_s,
            )
            final_action, pre_decisions, pre_verdict = self._pipeline.run_before_action(ctx)
            outcomes = tuple(f"{d.middleware}:{d.outcome}" for d in pre_decisions)

            if pre_verdict.outcome != "ALLOW":
                trace_events.append(
                    {
                        "turn": turn_idx,
                        "sim_time_s": obs.sim_time_s,
                        "event": "pre_action_blocked",
                        "action_id": final_action.action_id,
                        "outcome": pre_verdict.outcome,
                        "reasons": list(pre_verdict.reasons),
                        "wait": wait_info,
                    }
                )
                context_engine.append(
                    TurnRecord(
                        turn_index=turn_idx,
                        sim_time_s=obs.sim_time_s,
                        action_summary=f"{final_action.kind}:{final_action.skill_name or ''}",
                        feedback_summary=",".join(pre_verdict.reasons),
                        accepted=False,
                        middleware_outcomes=outcomes,
                    )
                )
                if pre_verdict.outcome == "SAFE_STOP":
                    safe_stopped = True
                    failure_reason = ",".join(pre_verdict.reasons) or "SAFE_STOP"
                    break
                continue

            pre_step_obs = obs
            feedback = client.step(episode_id, final_action)
            steps_executed += 1
            if feedback.observation is not None:
                obs = feedback.observation
            if feedback.accepted and final_action.kind == "skill" and final_action.skill_name:
                completed_steps.append(
                    {
                        "skill": final_action.skill_name,
                        "params": dict(final_action.params),
                        "action_id": final_action.action_id,
                        "step_id": final_action.step_id,
                        "accepted": True,
                    }
                )
                trace_events.append(
                    {
                        "turn": turn_idx,
                        "sim_time_s": obs.sim_time_s,
                        "event": "step_committed",
                        "action_id": final_action.action_id,
                        "skill_name": final_action.skill_name,
                        "completed_step_count": len(completed_steps),
                    }
                )

            post_decisions = self._pipeline.run_after_step(ctx, feedback)
            fb_summary = feedback.message
            edge_verdict_info: dict[str, Any] | None = None
            if self._config.enable_edge_feedback:
                verdict = self._feedback.verify(
                    action=final_action,
                    observation=obs,
                    prev_observation=pre_step_obs,
                )
                if verdict.edge_request:
                    edge_requests += 1
                fb_summary = f"{feedback.message} | edge_verify={verdict.summary}"
                edge_verdict_info = {
                    "satisfied": verdict.satisfied,
                    "summary": verdict.summary,
                    "broken_effects": list(verdict.broken_effects),
                }

            if any(d.outcome == "LOCAL_RECOVER" for d in post_decisions):
                local_retries_used += 1

            trace_events.append(
                {
                    "turn": turn_idx,
                    "sim_time_s": obs.sim_time_s,
                    "event": "step_executed",
                    "action_id": final_action.action_id,
                    "kind": final_action.kind,
                    "skill_name": final_action.skill_name,
                    "tcp_pose": [round(float(v), 4) for v in obs.tcp_pose[:3]],
                    "gripper_open": obs.gripper_open,
                    "accepted": feedback.accepted,
                    "done": feedback.done,
                    "error_code": feedback.error_code,
                    "message": feedback.message,
                    **({"physics_steps": feedback.physics_steps} if everyday else {}),
                    "safety_violation": feedback.safety_violation,
                    "rationale": proposal.rationale,
                    "parse_error": proposal.metadata.get("parse_error"),
                    "edge_verdict": edge_verdict_info,
                    "pre_decisions": [
                        {
                            "middleware": d.middleware,
                            "outcome": d.outcome,
                            "reasons": list(d.reasons),
                        }
                        for d in pre_decisions
                    ],
                    "post_decisions": [
                        {
                            "middleware": d.middleware,
                            "outcome": d.outcome,
                            "reasons": list(d.reasons),
                        }
                        for d in post_decisions
                    ],
                    "wait": wait_info,
                }
            )
            context_engine.append(
                TurnRecord(
                    turn_index=turn_idx,
                    sim_time_s=obs.sim_time_s,
                    action_summary=f"{final_action.kind}:{final_action.skill_name or ''}",
                    feedback_summary=fb_summary,
                    accepted=feedback.accepted,
                    middleware_outcomes=outcomes,
                )
            )

            recovery_scheduled = False
            if (
                not feedback.accepted
                and not feedback.done
                and final_action.kind == "skill"
                and local_retries_used < 2
            ):
                if self._config.replan_on_failure and hasattr(self._planner, "request_replan"):
                    replan_events += 1
                    recovery_scheduled = True
                    self._planner.request_replan(
                        f"{final_action.skill_name}:{feedback.error_code or feedback.message}"
                    )
                    trace_events.append(
                        {
                            "turn": turn_idx,
                            "sim_time_s": obs.sim_time_s,
                            "event": "cloud_replan_requested",
                            "failed_skill": final_action.skill_name,
                            "error_code": feedback.error_code,
                        }
                    )
                elif self._config.local_recovery_enabled and hasattr(self._planner, "queue_retry"):
                    local_retries_used += 1
                    agent_local_recoveries += 1
                    recovery_scheduled = True
                    self._planner.queue_retry(final_action)
                    trace_events.append(
                        {
                            "turn": turn_idx,
                            "sim_time_s": obs.sim_time_s,
                            "event": "local_recovery_queued",
                            "failed_skill": final_action.skill_name,
                            "error_code": feedback.error_code,
                        }
                    )
            if feedback.safety_violation or any(d.outcome == "SAFE_STOP" for d in post_decisions):
                safe_stopped = True
                failure_reason = feedback.error_code or "SAFE_STOP"
                break
            if feedback.done:
                online_reported_complete = True
                break
            if everyday and not feedback.accepted and not recovery_scheduled:
                failure_reason = feedback.error_code or feedback.message or "SKILL_FAILED"
                break

        offline = client.stop_episode(episode_id)
        wall_duration_s = round(time.monotonic() - t_wall0, 6)

        trace_path_str: str | None = None
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            events_file = trace_dir / "events.jsonl"
            events_file.write_text(
                "\n".join(json.dumps(ev, sort_keys=True) for ev in trace_events)
                + ("\n" if trace_events else ""),
                encoding="utf-8",
            )
            trace_path_str = str(events_file)

        status: Literal["COMPLETED", "FAILED", "TIMEOUT", "SAFE_STOPPED", "ERROR"]
        if safe_stopped or offline.safety_violation:
            status = "SAFE_STOPPED"
        elif offline.physical_success:
            status = "COMPLETED"
        else:
            status = "FAILED"

        metrics = offline.native_metrics
        ft_blocks = int(metrics.get("ft_shield_blocks", 0)) + (
            shield_mw.ft_shield_blocks if shield_mw is not None else 0
        )
        strict = (
            offline.physical_success
            and not offline.safety_violation
            and not bool(metrics.get("mtl_soft_violation"))
        )
        if everyday:
            strict = (
                strict and online_reported_complete and images_sent_count > 0 and parse_errors == 0
            )
        return EpisodeResultV1(
            run_id=run_id,
            case_id=case_id,
            benchmark=provenance.benchmark,
            task_id=task_id,
            seed=seed,
            status=status,
            physical_success=offline.physical_success,
            online_reported_complete=online_reported_complete,
            score=offline.score,
            safety_violation=offline.safety_violation,
            completed_resubmissions=(
                recovery_mw.completed_resubmissions if recovery_mw is not None else 0
            ),
            steps_executed=steps_executed,
            sim_duration_s=round(obs.sim_time_s, 6),
            wall_duration_s=wall_duration_s,
            cloud_requests=max(cloud_requests, int(getattr(self._planner, "cloud_requests", 0))),
            edge_requests=max(edge_requests, int(getattr(self._planner, "edge_requests", 0))),
            prompt_tokens=max(prompt_tokens, int(getattr(self._planner, "prompt_tokens", 0))),
            completion_tokens=max(
                completion_tokens, int(getattr(self._planner, "completion_tokens", 0))
            ),
            app_bytes=app_bytes,
            gate_rejections=gate_mw.rejections if gate_mw is not None else 0,
            local_recoveries=max(
                recovery_mw.local_recoveries if recovery_mw is not None else 0,
                agent_local_recoveries,
            ),
            provider_version=getattr(self._planner, "provider_version", None),
            planner_source=planner_source,
            images_sent_count=images_sent_count,
            moka_overlay_applied=moka_overlay_applied,
            camera_ids_used=camera_ids_used,
            mj_step_count=int(offline.native_metrics.get("mj_step_count", 0)),
            hold_steps=int(offline.native_metrics.get("hold_steps", 0)),
            render_frames=int(offline.native_metrics.get("render_frames", 0)),
            min_clearance_m=(
                float(offline.native_metrics["min_clearance_m"])
                if offline.native_metrics.get("min_clearance_m") is not None
                else None
            ),
            peak_wrist_force_n=float(metrics.get("peak_wrist_force_n", 0.0)),
            peak_wrist_torque_nm=float(metrics.get("peak_wrist_torque_nm", 0.0)),
            ft_shield_blocks=ft_blocks,
            compliance_iterations=int(metrics.get("compliance_iterations", 0)),
            strict_success=strict,
            lid_angle_deg=metrics.get("lid_angle_deg"),
            spill_ratio=metrics.get("spill_ratio"),
            beads_in_target_ratio=metrics.get("beads_in_target_ratio"),
            plug_insertion_depth_m=metrics.get("plug_insertion_depth_m"),
            base_slip_m=metrics.get("base_slip_m"),
            cloud_prompt_tokens=(
                int(getattr(self._planner, "cloud_prompt_tokens", 0)) if everyday else None
            ),
            cloud_completion_tokens=(
                int(getattr(self._planner, "cloud_completion_tokens", 0)) if everyday else None
            ),
            eval_rate_tok_s=(
                round(
                    completion_tokens / max(1e-6, cloud_wall_s + edge_wall_s),
                    3,
                )
                if (cloud_wall_s + edge_wall_s) > 0
                else 0.0
            ),
            failure_reason=failure_reason or offline.failure_reason,
            provenance=provenance,
            native_metrics={
                **metrics,
                **({"adaptive_turns": adaptive_turns} if adaptive_turns else {}),
                "ft_shield_blocks": ft_blocks,
                "context_compressions": context_engine.compressions_performed,
                "parse_errors": parse_errors,
                "safety_blocks": shield_mw.blocks if shield_mw is not None else 0,
                "world_clock_network_wait_s": (
                    round(world_clock.total_network_wait_s, 4) if world_clock is not None else 0.0
                ),
                "world_clock_inference_wait_s": (
                    round(world_clock.total_inference_wait_s, 4) if world_clock is not None else 0.0
                ),
                "cloud_wall_s": round(cloud_wall_s, 4),
                "edge_wall_s": round(edge_wall_s, 4),
                "planner_edge_requests": planner_edge_requests,
                "planner_source": planner_source,
                "images_sent_count": images_sent_count,
                "moka_overlay_applied": moka_overlay_applied,
                "camera_ids_used": camera_ids_used,
                "cloud_replans": replan_events,
                "provider_version": getattr(self._planner, "provider_version", None),
            },
            trace_path=trace_path_str,
        )
