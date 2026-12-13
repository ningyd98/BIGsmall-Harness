"""Serial, fail-closed Responses transport and online routing for the X5 adapter."""

from __future__ import annotations

import fcntl
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bigsmall_harness.evaluation.responses_ledger import (
    HARD_CAP_NUSD,
    MODEL,
    OPENAI_BASE_URL,
    SMOKE_CAP_NUSD,
    SOFT_CAP_NUSD,
    BudgetDenied,
    Phase,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.evaluation.responses_vision import (
    MAX_COUNTED_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    BudgetedResponsesVisionPlanClient,
)
from bigsmall_harness.policies.adaptive_router import AdaptiveRouterPolicy, RouteDecision

from .omlx_planner import OMLXPlanner

MAX_REQUEST = token_cost_nusd(MAX_COUNTED_INPUT_TOKENS + 128, MAX_OUTPUT_TOKENS)
ROOT = Path(__file__).resolve().parents[4] / "results/v17_robodojo"


class Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    model: Literal["Qwen3.5-9B-MLX-4bit"]
    mode: Literal["edge", "cloud", "adaptive"]
    max_cloud_calls_per_episode: int = Field(ge=0, le=18)
    image_width: Literal[384, 512]

    @model_validator(mode="after")
    def limits(self) -> Options:
        if (self.mode == "edge") != (self.max_cloud_calls_per_episode == 0):
            raise ValueError("inconsistent route budget")
        if self.mode == "adaptive" and self.max_cloud_calls_per_episode > 7:
            raise ValueError("router quota exceeded")
        return self


@dataclass
class Signals:
    initial: bool = True
    transition: bool = False
    failure: bool = False
    stalled: bool = False
    misses: int = 0
    confidence: float = 1.0
    schema_valid: bool = True
    ledger_valid: bool = True


def route(cfg: Options, used: int, role: str, instruction: str, s: Signals) -> RouteDecision:
    if used >= cfg.max_cloud_calls_per_episode:
        if cfg.mode == "cloud":
            raise BudgetDenied("episode quota")
        return RouteDecision("local", 0.0, "edge or quota")
    if cfg.mode == "cloud":
        return RouteDecision("cloud", 1.0, "cloud configuration")
    if role != "plan":
        return RouteDecision("local", 0.0, "near field")
    router = AdaptiveRouterPolicy()
    features = router.extract(
        scene_id="", instruction=instruction, observation=None, composite_history=s.transition
    )
    decision = router.decide_escalation(
        tier="local",
        schema_valid=s.schema_valid,
        ledger_valid=s.ledger_valid,
        effect_failed=s.failure,
        residual_improvement=0.0 if s.stalled else None,
        consecutive_failures=s.misses,
    )
    if decision.tier == "cloud":
        return RouteDecision("cloud", features.complexity, decision.reason, True)
    if s.confidence < router.confidence_threshold:
        return RouteDecision("cloud", features.complexity, "low visual confidence", True)
    if s.initial or s.transition:
        return RouteDecision("cloud", features.complexity, "global anchor")
    return RouteDecision("local", features.complexity, "routine")


def authorized() -> bool:
    return (
        os.getenv("BIGSMALL_VLM_ALLOW_PAID_CALL") == "true"
        and bool(os.getenv("OPENAI_API_KEY", "").strip())
        and os.getenv("BIGSMALL_V17_CLOUD_MODEL", MODEL) == MODEL
    )


def export(ledger: ResponsesLedger) -> dict[str, Any]:
    rows = ledger.receipts()
    data = dict(
        hard_cap_nusd=HARD_CAP_NUSD,
        soft_cap_nusd=SOFT_CAP_NUSD,
        smoke_cap_nusd=SMOKE_CAP_NUSD,
        model=MODEL,
        receipts=rows,
        charged_nusd=sum(int(row["charged_nusd"] or 0) for row in rows),
        committed_nusd=sum(
            int(
                row["charged_nusd"]
                if row["charged_nusd"] is not None
                else row["reserved_nusd"] or 0
            )
            for row in rows
        ),
        pending=sum(row["charged_nusd"] is None for row in rows),
    )
    target = ledger.path.with_name("cost_ledger.json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(target)
    return data


def precheck(ledger: ResponsesLedger, amount: int, phase: Phase) -> None:
    data = export(ledger)
    if (
        amount <= 0
        or data["pending"]
        or data["committed_nusd"] + amount > min(HARD_CAP_NUSD, SOFT_CAP_NUSD)
    ):
        raise BudgetDenied("unresolved receipt or insufficient global reserve")
    smoke = sum(int(r["charged_nusd"] or 0) for r in data["receipts"] if r["phase"] == "smoke")
    if phase == "smoke" and smoke + amount > SMOKE_CAP_NUSD:
        raise BudgetDenied("insufficient smoke reserve")


def probe(ledger: ResponsesLedger, client: httpx.Client) -> int:
    """One short text generation ever. Keep a pending hold on ambiguous failures."""
    if not authorized():
        raise BudgetDenied("paid mode is disabled")
    with ledger.path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ledger.receipts():
            raise BudgetDenied("probe already reserved")
        limit = 32
        precheck(ledger, token_cost_nusd(256, limit), "smoke")
        reservation = ledger.reserve(
            phase="smoke",
            run_id="probe",
            case_id="probe",
            counted_input_tokens=128,
            output_bound=limit,
        )
        try:
            result = client.post(
                OPENAI_BASE_URL + "/responses",
                headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()},
                json={
                    "model": MODEL,
                    "input": "Reply OK.",
                    "store": False,
                    "reasoning": {"effort": "low"},
                    "service_tier": "default",
                    "prompt_cache_options": {"mode": "explicit"},
                    "max_output_tokens": limit,
                },
            )
            if result.status_code != 200:
                return result.status_code
            info = result.json()
            usage = info["usage"]
            model = info["model"]
            if (
                (model != MODEL and not model.startswith(MODEL + "-"))
                or info["service_tier"] != "default"
                or any(
                    (usage.get("input_tokens_details") or {}).get(k, 0)
                    for k in ("cached_tokens", "cache_write_tokens")
                )
            ):
                raise BudgetDenied("unverified tariff")
            ledger.settle(
                reservation,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                provider_request_id=result.headers.get("x-request-id"),
                provider_model=model,
            )
            return result.status_code
        finally:
            export(ledger)


class Planner:
    def __init__(
        self, cfg: Options, directory: Path, *, local: OMLXPlanner | None = None, root: Path = ROOT
    ) -> None:
        self.cfg = cfg
        self.local = local or OMLXPlanner(model=cfg.model)
        self.root = root
        self.directory = directory
        self.used = 0
        self.cloud_http = 0
        self.halt = False

    def _paid(
        self,
        decision: RouteDecision,
        role: str,
        messages: list[dict[str, Any]],
        images: int,
        info: dict[str, Any],
    ) -> str:
        if (
            decision.tier != "cloud"
            or not authorized()
            or self.halt
            or self.used >= self.cfg.max_cloud_calls_per_episode
        ):
            raise BudgetDenied("cloud route disabled")
        phase = os.getenv("BIGSMALL_V17_PHASE")
        if phase not in ("smoke", "formal") or not (self.root / "frozen_c1.json").is_file():
            raise BudgetDenied("missing frozen evaluation")
        db = self.root / "cloud_budget.sqlite3"
        if not db.is_file():
            raise BudgetDenied("probe required")
        with db.with_suffix(".lock").open("a") as lock, httpx.Client(timeout=90) as http:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = ResponsesLedger(db)
            rows = ledger.receipts()
            if not rows or rows[0]["run_id"] != "probe" or (self.root / "cloud_stop.json").exists():
                raise BudgetDenied("cloud gate closed")
            precheck(ledger, MAX_REQUEST, "smoke" if phase == "smoke" else "formal")
            run = self.directory.name
            self.used = sum(r["run_id"] == run for r in rows)
            if self.used >= self.cfg.max_cloud_calls_per_episode:
                raise BudgetDenied("durable episode quota")
            client = BudgetedResponsesVisionPlanClient(
                ledger,
                http=http,
                phase="smoke" if phase == "smoke" else "formal",
                run_id=run,
                case_id=role,
            )
            self.cloud_http += 1
            result = client._send(
                body={"model": MODEL, "messages": messages},
                headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()},
                used_cameras=tuple(str(i) for i in range(images)),
                overlay_applied=True,
            )
            new = export(ledger)["receipts"][len(rows) :]
            self.used += len(new)
            info.update(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cloud_calls=result.calls,
                receipts=new,
                cloud_cost_nusd=sum(int(r["charged_nusd"] or 0) for r in new),
            )
            if result.error:
                if "generation status: incomplete" in result.error:
                    return ""
                (self.root / "cloud_stop.json").write_text(
                    json.dumps({"error": result.error, "run": run})
                )
                self.halt = True
                raise BudgetDenied(result.error)
            return result.text

    def request(
        self,
        decision: RouteDecision,
        role: str,
        system: str,
        prompt: str,
        images: list[str],
        schema: dict[str, Any],
        info: dict[str, Any],
    ) -> str:
        if not images:
            raise ValueError("RGB evidence required")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        info.update(
            route_tier=decision.tier,
            reason=decision.reason,
            role=role,
            early_escalation=decision.early_escalation,
            complexity=decision.complexity,
            cloud_cost_nusd=0,
            cloud_calls=0,
            images=len(images),
            error=None,
        )
        start = time.monotonic()
        before = self.cloud_http
        try:
            if decision.tier == "cloud":
                return self._paid(decision, role, messages, len(images), info)
            gateway = self.local.gateway
            if any(
                p.tier != "edge" or p.base_url != "http://127.0.0.1:18234/v1"
                for p in gateway.profiles
            ):
                raise RuntimeError("non-loopback edge endpoint")
            result = gateway.complete_edge(
                messages,
                max_output_tokens=240,
                chat_template_kwargs={"enable_thinking": False},
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": role, "strict": True, "schema": schema},
                },
            )
            info.update(
                prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens
            )
            return result.text
        finally:
            info["latency_ms"] = (time.monotonic() - start) * 1000
            if decision.tier == "local":
                assert self.cloud_http == before and info["cloud_cost_nusd"] == 0
