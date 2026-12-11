"""The paid vision path reserves real request bounds and leaves ambiguous usage reserved."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from bigsmall_harness.evaluation.responses_ledger import (
    MODEL,
    BudgetDenied,
    Phase,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.evaluation.responses_vision import (
    MAX_OUTPUT_TOKENS,
    BudgetedResponsesVisionPlanClient,
)

_CAMERA = "overhead_rgbd"
_BODY = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "Return JSON."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Observe the scene."},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
            ],
        },
    ],
}


def _request(ledger: ResponsesLedger, transport: httpx.MockTransport, *, phase: Phase = "smoke"):
    with httpx.Client(transport=transport) as http:
        vision = BudgetedResponsesVisionPlanClient(
            ledger, http=http, phase=phase, run_id=phase, case_id="s1"
        )
        return vision._send(
            body=_BODY,
            headers={"Authorization": "Bearer mock"},
            used_cameras=(_CAMERA,),
            overlay_applied=False,
        )


def test_identical_multimodal_input_is_counted_and_reserved_before_paid_send(
    tmp_path: Path,
) -> None:
    import json

    ledger = ResponsesLedger(tmp_path / "provider.db")
    counted = {}

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/input_tokens"):
            counted.update(body)
            return httpx.Response(200, json={"input_tokens": 2000})
        assert request.url.path == "/v1/responses"
        assert all(body[key] == value for key, value in counted.items())
        assert body["max_output_tokens"] == MAX_OUTPUT_TOKENS
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert body["service_tier"] == "default"
        assert body["store"] is False
        reservation = ledger.receipts()[0]
        assert reservation["charged_nusd"] is None
        assert reservation["input_bound"] >= 2000
        assert reservation["output_bound"] == MAX_OUTPUT_TOKENS
        return httpx.Response(
            200,
            headers={"x-request-id": "unit-test-request"},
            json={
                "status": "completed",
                "model": MODEL,
                "service_tier": "default",
                "usage": {"input_tokens": 2000, "output_tokens": 30},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
            },
        )

    plan = _request(ledger, httpx.MockTransport(handle))
    assert plan.text == "{}"
    assert plan.error is None
    assert plan.calls == 1
    assert plan.camera_ids == (_CAMERA,)
    assert ledger.receipts()[0]["charged_nusd"] == token_cost_nusd(2000, 30)
    assert "Bearer" not in str(ledger.receipts())


def test_smoke_cap_blocks_before_generation(tmp_path: Path) -> None:
    ledger = ResponsesLedger(tmp_path / "provider.db")
    prior = ledger.reserve(
        phase="smoke", run_id="old", case_id="old", counted_input_tokens=5000, output_bound=48_200
    )
    ledger.settle(
        prior,
        input_tokens=5000,
        output_tokens=48_200,
        provider_request_id="old",
        provider_model=MODEL,
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/input_tokens")
        return httpx.Response(200, json={"input_tokens": 2000})

    plan = _request(ledger, httpx.MockTransport(handle))
    assert plan.calls == 0
    assert plan.images_sent == 0
    assert plan.error and "smoke limit" in plan.error
    assert len(ledger.receipts()) == 1


def test_transient_free_count_failure_retries_before_a_single_paid_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = ResponsesLedger(tmp_path / "provider.db")
    counts = generations = 0
    monkeypatch.setattr("bigsmall_harness.evaluation.responses_vision.time.sleep", lambda _: None)

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal counts, generations
        if request.url.path.endswith("/input_tokens"):
            counts += 1
            assert not ledger.receipts()
            if counts == 1:
                raise httpx.ReadTimeout("transient free count failure", request=request)
            return httpx.Response(200, json={"input_tokens": 2000})
        generations += 1
        assert len(ledger.receipts()) == 1
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "model": MODEL,
                "service_tier": "default",
                "usage": {"input_tokens": 2000, "output_tokens": 30},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
            },
        )

    plan = _request(ledger, httpx.MockTransport(handle))
    assert (counts, generations, plan.calls) == (2, 1, 1)
    assert plan.error is None
    assert ledger.receipts()[0]["charged_nusd"] == token_cost_nusd(2000, 30)


def test_unknown_billing_survives_process_reopen_and_stops_future_dispatch(tmp_path: Path) -> None:
    ledger_path = tmp_path / "provider.db"

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"input_tokens": 2000})
        raise httpx.ReadTimeout("mock timeout", request=request)

    plan = _request(ResponsesLedger(ledger_path), httpx.MockTransport(handle))
    assert plan.calls == 1
    assert plan.error
    reopened = ResponsesLedger(ledger_path)
    assert reopened.receipts()[0]["charged_nusd"] is None
    with pytest.raises(BudgetDenied, match="reconciled"):
        reopened.reserve(
            phase="formal", run_id="formal", case_id="f1", counted_input_tokens=20, output_bound=30
        )


def test_formal_deferral_keeps_unknown_receipt_and_counts_entire_hold(tmp_path: Path) -> None:
    path = tmp_path / "provider.db"
    ledger = ResponsesLedger(path)
    reservation = ledger.reserve(
        phase="formal", run_id="formal", case_id="f1", counted_input_tokens=1023, output_bound=768
    )
    assert ledger.defer_formal_charge(reservation.request_no) == 3_699_520_000
    reopened = ResponsesLedger(path)
    receipt = reopened.receipts()[0]
    assert receipt["charged_nusd"] is None
    assert receipt["reserved_nusd"] == 9_982_000
    assert receipt["deferred_hold_nusd"] == 3_699_520_000
    with pytest.raises(BudgetDenied, match="cumulative soft limit"):
        reopened.reserve(
            phase="formal",
            run_id="formal",
            case_id="f2",
            counted_input_tokens=20,
            output_bound=600_000,
        )
    reopened.reserve(
        phase="formal", run_id="formal", case_id="f2", counted_input_tokens=20, output_bound=768
    )


def test_reported_tariff_mismatch_cannot_use_standard_deferral(tmp_path: Path) -> None:
    ledger = ResponsesLedger(tmp_path / "provider.db")

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"input_tokens": 2000})
        return httpx.Response(
            200,
            headers={"x-request-id": "reported-priority-tier"},
            json={
                "status": "completed",
                "model": MODEL,
                "service_tier": "priority",
                "usage": {"input_tokens": 2000, "output_tokens": 30},
                "output": [],
            },
        )

    output = _request(ledger, httpx.MockTransport(handle), phase="formal")
    assert output.error and "unverified billing tier" in output.error
    receipt = ledger.receipts()[0]
    assert receipt["provider_request_id"] == "reported-priority-tier"
    assert receipt["charged_nusd"] is None
    with pytest.raises(BudgetDenied, match="tariff mismatch"):
        ledger.defer_formal_charge(1)


@pytest.mark.parametrize(
    ("actual_input", "actual_output"),
    ((1000, 900), (149, 1), (5, 31)),
)
def test_recorded_bound_violation_stops_later_mock_requests(
    tmp_path: Path, actual_input: int, actual_output: int
) -> None:
    ledger = ResponsesLedger(tmp_path / "provider.db")
    reservation = ledger.reserve(
        phase="formal", run_id="formal", case_id="f1", counted_input_tokens=20, output_bound=30
    )
    with pytest.raises(RuntimeError, match="exceeded"):
        ledger.settle(
            reservation,
            input_tokens=actual_input,
            output_tokens=actual_output,
            provider_request_id="x",
            provider_model=MODEL,
        )
    assert ledger.receipts()[0]["charged_nusd"] == token_cost_nusd(actual_input, actual_output)
    with pytest.raises(BudgetDenied, match="reconciled"):
        ledger.reserve(
            phase="formal", run_id="formal", case_id="f2", counted_input_tokens=20, output_bound=30
        )


@pytest.mark.parametrize(
    ("method", "override"),
    (
        ("M8_adaptive_router", {"edge_base_url": "https://edge.invalid/v1"}),
        ("M8_adaptive_router", {"edge_model": "wrong-model"}),
        ("M8_adaptive_router", {"edge_api_key_env": "OPENAI_API_KEY"}),
        ("M7_zs_full", {"edge_backend": "ollama"}),
    ),
)
def test_guarded_matrix_cannot_route_through_unmetered_vlm(
    monkeypatch: pytest.MonkeyPatch, method: str, override: dict[str, str]
) -> None:
    root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from run_v15_exp12_cloud import _verify_design
    from verify_v15_everyday_smoke import _seed_plan

    from bigsmall_harness.evaluation.runner import load_eval_matrix

    spec, presets = load_eval_matrix(root / "configs/matrices/exp12_everyday_cloud.yaml")
    seeds = _seed_plan(None, 8)
    _verify_design(spec, presets, seeds)
    overridden = tuple(
        preset.model_copy(update=override) if preset.agent_id == method else preset
        for preset in presets
    )
    with pytest.raises(ValueError, match="Invalid paid preset"):
        _verify_design(spec, overridden, seeds)


def test_case_error_keeps_real_billing_from_guard_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from run_v15_exp12_cloud import _report, _summary_with_receipts

    from bigsmall_harness.evaluation.runner import load_agent_preset
    from bigsmall_harness.schemas import EpisodeResultV1, ProvenanceRecord

    preset = load_agent_preset(root / "configs/agents/v15_M7_zs_full.yaml")
    method = preset.agent_id
    run = tmp_path / "formal"
    case_id = f"{method}__S-F1__s1"
    case = EpisodeResultV1(
        run_id=run.name,
        case_id=case_id,
        benchmark="generalized_sim",
        task_id="S-F1",
        seed=1,
        status="ERROR",
        physical_success=False,
        online_reported_complete=False,
        score=0.0,
        failure_reason="RUNNER_EXCEPTION:RuntimeError:synthetic unit test",
        provenance=ProvenanceRecord(
            benchmark="generalized_sim",
            manifest_sha256="unit-test-manifest",
            agent_id=method,
            agent_config_sha256=preset.config_sha256(),
            clock_domain=preset.clock_domain,
            transport="inprocess",
            safety_profile=preset.safety_profile,
        ),
    )
    destination = run / "cases" / case_id / "result.json"
    destination.parent.mkdir(parents=True)
    destination.write_text(case.model_dump_json())
    ledger = ResponsesLedger(tmp_path / "provider.db")
    hold = ledger.reserve(
        phase="formal", run_id=run.name, case_id=case_id, counted_input_tokens=1200, output_bound=50
    )
    ledger.settle(
        hold,
        input_tokens=1200,
        output_tokens=40,
        provider_request_id="unit-test",
        provider_model=MODEL,
    )

    gate = _report(run, "formal", {"S-F1": (1,)}, (preset,), {}, ledger.receipts(), None)
    method_summary = gate["methods"][method]
    assert gate["expected_cases"] == gate["cases"] == method_summary["cases"] == 1
    assert method_summary["cloud_requests"] == 1
    assert method_summary["cloud_input_tokens"] == 1200
    assert method_summary["cloud_output_tokens"] == 40
    assert method_summary["total_tokens"] == 1240
    assert method_summary["cost_nusd"] == token_cost_nusd(1200, 40)
    assert gate["provider_billing_by_case"][case_id]["cloud_requests"] == 1
    assert gate["ok"] is False
    assert gate["case_errors"][case_id]
    summary = _summary_with_receipts("unit-test", run.name, [case], gate)
    assert summary["total_cloud_requests"] == 1
    assert summary["total_tokens"] == 1240
    assert summary["total_cost_usd"] == 0.0028
    assert summary["cases"][0]["cloud_requests"] == 1
    assert summary["cases"][0]["cost_usd"] == 0.0028
    assert EpisodeResultV1.model_validate_json(destination.read_bytes()) == case


@pytest.mark.parametrize(
    ("m7", "m8", "m1", "expected"),
    (
        (10, 10, 10, 8),
        (60, 30, 70, 6),
        (80, 40, 80, 5),
        (150, 10, 80, 4),
    ),
)
def test_formal_size_uses_pilot_unit_prices_and_includes_smoke(
    monkeypatch: pytest.MonkeyPatch, m7: int, m8: int, m1: int, expected: int
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent / "scripts"))
    from run_v15_exp12_cloud import M1, M7, M8, _planned_size

    method_prices = {M7: m7, M8: m8, M1: m1}
    smoke = {
        "methods": {
            name: {"cases": 2, "cost_nusd": 2_000_000 * price}
            for name, price in method_prices.items()
        },
        "cumulative_cost_nusd": 2_000_000 * sum(method_prices.values()),
    }
    chosen, projection = _planned_size(smoke)
    assert chosen == expected
    assert float(projection[chosen]) <= 9.50
