"""Budgeted vision generation using the same pre-counted Responses input."""

from __future__ import annotations

import time
from typing import Any

import httpx

from bigsmall_harness.evaluation.responses_ledger import (
    MODEL,
    OPENAI_BASE_URL,
    BudgetDenied,
    Phase,
    ResponsesLedger,
)
from bigsmall_harness.runtime.generalized_planner import VisionPlanClient, _RawPlan

MAX_OUTPUT_TOKENS = 768
MAX_COUNTED_INPUT_TOKENS = 6_000
_INPUT_PATH = f"{OPENAI_BASE_URL}/responses/input_tokens"
_GENERATE_PATH = f"{OPENAI_BASE_URL}/responses"
_RETRYABLE_COUNT_STATUSES = frozenset((408, 429, 500, 502, 503, 504))


class BudgetedResponsesVisionPlanClient(VisionPlanClient):
    def __init__(
        self,
        ledger: ResponsesLedger,
        *,
        http: httpx.Client,
        phase: Phase,
        run_id: str,
        case_id: str,
    ) -> None:
        super().__init__(
            model=MODEL,
            base_url=OPENAI_BASE_URL,
            api_key_env="OPENAI_API_KEY",
            max_completion_tokens=MAX_OUTPUT_TOKENS,
        )
        self._ledger = ledger
        self._http = http
        self._phase = phase
        self._run_id = run_id
        self._case_id = case_id

    def _count_input(self, common: dict[str, Any], headers: dict[str, str]) -> int:
        # Count requests are free and precede any durable paid reservation.
        for attempt in range(3):
            try:
                response = self._http.post(_INPUT_PATH, headers=headers, json=common)
                response.raise_for_status()
                counted = response.json()["input_tokens"]
                if type(counted) is not int or not 0 < counted <= MAX_COUNTED_INPUT_TOKENS:
                    raise BudgetDenied("Input exceeds the preregistered per-request limit")
                return counted
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                if attempt == 2 or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in _RETRYABLE_COUNT_STATUSES
                ):
                    raise
                time.sleep(0.25 * 2**attempt)
        raise RuntimeError("Input token counting did not complete")

    def _send(
        self,
        *,
        body: dict[str, Any],
        headers: dict[str, str],
        used_cameras: tuple[str, ...],
        overlay_applied: bool,
    ) -> _RawPlan:
        started = time.monotonic()
        error = None
        sent = False
        input_tokens = output_tokens = 0
        provider = None
        text = ""
        try:
            if not headers.get("Authorization"):
                raise BudgetDenied("The OpenAI credential is unavailable")
            if body["model"] != MODEL or not used_cameras:
                raise BudgetDenied(
                    "Cloud generation requires the configured model and camera frames"
                )
            system, user = body["messages"]
            input_parts = []
            for part in user["content"]:
                if part["type"] == "text":
                    input_parts.append({"type": "input_text", "text": part["text"]})
                else:
                    input_parts.append(
                        {
                            "type": "input_image",
                            "image_url": part["image_url"]["url"],
                            "detail": "auto",
                        }
                    )
            common = {
                "model": MODEL,
                "input": [
                    {"role": "developer", "content": system["content"]},
                    {"role": "user", "content": input_parts},
                ],
                "truncation": "disabled",
            }
            counted = self._count_input(common, headers)
            reservation = self._ledger.reserve(
                phase=self._phase,
                run_id=self._run_id,
                case_id=self._case_id,
                counted_input_tokens=counted,
                output_bound=MAX_OUTPUT_TOKENS,
            )
            sent = True
            generation = self._http.post(
                _GENERATE_PATH,
                headers={
                    **headers,
                    "X-Client-Request-Id": f"exp12-{self._run_id}-{reservation.request_no}",
                },
                json={
                    **common,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "service_tier": "default",
                    "store": False,
                    "prompt_cache_options": {"mode": "explicit"},
                    "reasoning": {"effort": "low"},
                },
            )
            generation.raise_for_status()
            payload = generation.json()
            usage = payload["usage"]
            provider = payload["model"]
            if not isinstance(provider, str) or not (
                provider == MODEL or provider.startswith(MODEL + "-")
            ):
                self._ledger.record_tariff_mismatch(
                    reservation,
                    provider_request_id=generation.headers.get("x-request-id"),
                    provider_model=(
                        provider if isinstance(provider, str) and provider else "unknown"
                    ),
                )
                raise RuntimeError("Provider returned an unverified billing model")
            billable_input = usage["input_tokens"]
            billable_output = usage["output_tokens"]
            if type(billable_input) is not int or type(billable_output) is not int:
                raise RuntimeError("Provider returned non-integer usage")
            input_tokens = billable_input
            output_tokens = billable_output
            details = usage.get("input_tokens_details") or {}
            if payload.get("service_tier") != "default" or any(
                details.get(field, 0) for field in ("cached_tokens", "cache_write_tokens")
            ):
                self._ledger.record_tariff_mismatch(
                    reservation,
                    provider_request_id=generation.headers.get("x-request-id"),
                    provider_model=provider,
                )
                raise RuntimeError("Provider returned an unverified billing tier or cache usage")
            self._ledger.settle(
                reservation,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                provider_request_id=generation.headers.get("x-request-id"),
                provider_model=provider,
            )
            if payload["status"] != "completed":
                raise RuntimeError(f"Provider generation status: {payload['status']}")
            text = "".join(
                part["text"]
                for item in payload["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
        except httpx.HTTPStatusError as exc:
            route = "generation" if sent else "input counting"
            error = f"OpenAI {route} HTTP {exc.response.status_code}"
        except (httpx.RequestError, KeyError, TypeError, ValueError):
            route = "generation" if sent else "input counting"
            error = f"OpenAI {route} failed or returned unreadable usage"
        except RuntimeError as exc:
            error = str(exc)
        return _RawPlan(
            text=text,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            wall_s=time.monotonic() - started,
            provider=provider,
            images_sent=len(used_cameras) if sent else 0,
            overlay_applied=overlay_applied and sent,
            camera_ids=used_cameras if sent else (),
            calls=int(sent),
            error=error,
        )
