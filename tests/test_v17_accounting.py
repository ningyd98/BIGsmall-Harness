"""Integration tests for the actual v1.7 request path with in-memory HTTP only."""

import json

import httpx
import pytest

from bigsmall_harness.evaluation.responses_ledger import (
    MODEL,
    BudgetDenied,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.integrations.robodojo.routing import (
    Options,
    Planner,
    Signals,
    export,
    probe,
    route,
)


def test_budgeted_vision_and_restart_quota(monkeypatch, tmp_path):
    events = []

    def server(request):
        assert request.url.host == "api.openai.com"
        body = json.loads(request.content)
        assert body["model"] == MODEL
        events.append(request.url.path)
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"input_tokens": 450})
        assert body["store"] is False and body["service_tier"] == "default"
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        return httpx.Response(
            200,
            json=dict(
                status="completed",
                service_tier="default",
                model=MODEL,
                usage=dict(input_tokens=12 if len(events) == 1 else 450, output_tokens=20),
                output=[dict(type="message", content=[dict(type="output_text", text="{}")])],
            ),
        )

    client_class = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(server), **kwargs),
    )
    monkeypatch.setenv("BIGSMALL_VLM_ALLOW_PAID_CALL", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("BIGSMALL_V17_PHASE", "smoke")
    monkeypatch.setenv("BIGSMALL_V17_CLOUD_MODEL", MODEL)
    cfg = Options(
        mode="adaptive", model="Qwen3.5-9B-MLX-4bit", max_cloud_calls_per_episode=1, image_width=384
    )
    anchor = route(cfg, 0, "plan", "", Signals())
    planner = Planner(cfg, tmp_path / "evaluation", root=tmp_path)
    ledger = ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    with pytest.raises(BudgetDenied):
        planner.request(anchor, "plan", "s", "p", ["im"], {}, {})
    assert not events
    (tmp_path / "frozen_c1.json").write_text("{}")
    with httpx.Client() as client:
        assert probe(ledger, client) == 200
    info = {}
    assert planner.request(anchor, "plan", "s", "p", ["im"], {}, info) == "{}"
    assert info["cloud_cost_nusd"] == token_cost_nusd(450, 20)
    assert info["cloud_calls"] == planner.used == 1
    assert export(ledger)["charged_nusd"] == token_cost_nusd(462, 40)
    assert route(cfg, planner.used, "plan", "", Signals(failure=True)).tier == "local"
    restarted = Planner(cfg, tmp_path / "evaluation", root=tmp_path)
    with pytest.raises(BudgetDenied):
        restarted.request(anchor, "plan", "s", "p", ["im"], {}, {})
    assert events == ["/v1/responses", "/v1/responses/input_tokens", "/v1/responses"]


@pytest.mark.parametrize("version", ["no-key", "flag-off", "unexpected-model"])
def test_authorization_failures_never_send(monkeypatch, tmp_path, version):
    def forbidden(request):
        pytest.fail("disallowed HTTP request")

    monkeypatch.setenv("OPENAI_API_KEY", " " if version == "no-key" else "fixture")
    monkeypatch.setenv("BIGSMALL_VLM_ALLOW_PAID_CALL", "false" if version == "flag-off" else "true")
    monkeypatch.setenv(
        "BIGSMALL_V17_CLOUD_MODEL", "unknown" if version == "unexpected-model" else MODEL
    )
    db = ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    with (
        httpx.Client(transport=httpx.MockTransport(forbidden)) as client,
        pytest.raises(BudgetDenied),
    ):
        probe(db, client)
    assert not db.receipts()
