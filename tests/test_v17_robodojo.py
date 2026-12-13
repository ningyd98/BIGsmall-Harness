"""X5 kinematics, two-stage feedback, G4, router and durable billing gates."""

import json
import math
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml

from bigsmall_harness.evaluation.responses_ledger import (
    HARD_CAP_NUSD,
    MODEL,
    SMOKE_CAP_NUSD,
    SOFT_CAP_NUSD,
    BudgetDenied,
    ResponsesLedger,
    token_cost_nusd,
)
from bigsmall_harness.integrations.robodojo.actions import (
    DirectTarget,
    Manipulation,
    MoveGraspPoint,
    ground,
)
from bigsmall_harness.integrations.robodojo.direct_eef import (
    GRASP_POINT_OFFSET_M,
    TABLETOP_FLOOR_Z,
    TOP_DOWN_QUAT_WXYZ,
    angles_to_quat,
    flange_to_grasp_values,
    grasp_values_to_flange,
    grasp_xyz,
    interpolate_grasps,
    quat_to_angles,
    tool_axis,
)
from bigsmall_harness.integrations.robodojo.hybrid import HybridPolicy
from bigsmall_harness.integrations.robodojo.middleware_bridge import (
    VisualVerdict,
    ZeroGTVisualEffectVerifier,
)
from bigsmall_harness.integrations.robodojo.omlx_planner import CAMERAS, OMLXPlanner
from bigsmall_harness.integrations.robodojo.routing import (
    MAX_REQUEST,
    Options,
    Planner,
    Signals,
    export,
    precheck,
    probe,
    route,
)
from bigsmall_harness.integrations.robodojo.servo import reticle, wrist_residual

CFG = Path(__file__).parents[1] / "configs/agents"
EDGE = CFG / "v17_robodojo_M_edge_9b.yaml"
ADAPT = CFG / "v17_robodojo_M8_cloud_edge_router.yaml"
STATE = np.array(
    [-0.24, -0.14, 1.0, *TOP_DOWN_QUAT_WXYZ, 1.0, 0.24, -0.14, 1.0, *TOP_DOWN_QUAT_WXYZ, 1.0]
)


def test_angles_and_grasp_round_trip():
    for angles in np.random.default_rng(10).uniform([-180, -89, -180], [180, 89, 180], (200, 3)):
        q = angles_to_quat(*angles)
        assert max(abs(np.array(quat_to_angles(-q)) - angles)) < 1e-4
        flange = np.r_[0.05, 0.04, 0.93, q]
        values = flange_to_grasp_values(flange)
        back = grasp_values_to_flange(values)
        assert np.linalg.norm(back[:3] - flange[:3]) < 1e-6
        assert math.degrees(2 * math.acos(min(1, abs(back[3:] @ q)))) < 1e-4
        assert np.isclose(np.linalg.norm(grasp_xyz(flange) - flange[:3]), GRASP_POINT_OFFSET_M)


@pytest.mark.parametrize("side", [-90, 90])
def test_poles_and_world_axes(side):
    q = angles_to_quat(35, side, 73)
    assert abs(q @ angles_to_quat(*quat_to_angles(q))) == pytest.approx(1)
    assert np.allclose(tool_axis(angles_to_quat(0, 0, 0)), [0, 0, -1])
    assert np.allclose(tool_axis(angles_to_quat(90, 0, 0)), [0, 1, 0])
    assert np.allclose(tool_axis(angles_to_quat(0, 90, 0)), [-1, 0, 0])


@pytest.mark.parametrize("bad", [[0, 0, 0, 0], [1, np.inf, 1, 0], [1, 1, 1]])
def test_rejects_bad_rotation(bad):
    with pytest.raises(ValueError):
        quat_to_angles(np.array(bad))


def test_synchronized_pivot_all_samples_and_increment_units():
    plan = MoveGraspPoint(
        primitive="MoveGraspPoint",
        left=DirectTarget(dpitch=35, droll=23),
        right=DirectTarget(dx=-4, z=0.9, yaw_deg=16),
    )
    frames = interpolate_grasps(STATE, plan.poses(STATE))
    assert all(np.linalg.norm(grasp_xyz(row) - grasp_xyz(STATE)) < 1e-6 for row in frames)
    assert np.allclose(grasp_xyz(frames[-1, 8:]), [0.236, -0.14, 0.9])
    assert np.max(np.linalg.norm(np.diff(frames[:, :3], axis=0), axis=1)) <= 0.012
    assert grasp_xyz(DirectTarget(z=0.72).resolve(STATE[:8]))[2] == pytest.approx(TABLETOP_FLOOR_Z)
    with pytest.raises(ValueError):
        DirectTarget(x=0.1, dx=10).resolve(STATE[:8])


@pytest.mark.parametrize("primitive", ["Pick", "Place", "Slide"])
def test_hover_settle_and_lift(primitive):
    p = Manipulation(
        primitive=primitive, arm="left", u=315, v=450, height_mm=38, yaw_deg=0, end_u=375, end_v=480
    )
    tgt = ground(p, [], np.zeros(2))
    g = float(primitive == "Pick")
    hover = tgt.hover(g)
    assert np.allclose(grasp_xyz(hover.poses[0]) - tgt.point, [0, 0, 0.1])
    stages = tgt.finish(tgt.point, g)
    assert stages[-1].name == "lift"
    if primitive == "Slide":
        assert stages[-2].name == "slide"
    else:
        assert stages[-2].name == "settle" and stages[-2].dwell == 5
        assert stages[-1].poses[0][7] == stages[-2].poses[0][7] == 1 - g


def test_reticle_sign_changes_with_orientation():
    u, v = reticle(0.1)
    assert np.allclose(wrist_residual((u, v), 0.1, 0), 0)
    assert wrist_residual((u + 10, v), 0.1, 0)[0] > 0
    assert wrist_residual((u, v + 10), 0.1, 0)[1] < 0
    assert wrist_residual((u + 10, v), 0.1, 90)[1] > 0


@pytest.mark.parametrize(
    ("outcome", "change", "error", "grip", "confidence", "expected"),
    [
        ("succeeded", True, 0.001, 0, 0.9, "succeeded"),
        ("failed", True, 0.001, 0, 0.9, "failed"),
        ("succeeded", False, 0.001, 0, 0.9, "uncertain"),
        ("succeeded", True, 0.025, 0, 0.99, "failed"),
        ("succeeded", True, 0.01, 0.99, 0.9, "failed"),
        ("succeeded", True, 0.01, 0, 0.1, "uncertain"),
        ("uncertain", True, 0.001, 0, 0.9, "uncertain"),
    ],
)
def test_dual_evidence(outcome, change, error, grip, confidence, expected):
    a = {k: np.zeros((480, 640, 3), np.uint8) for k in CAMERAS}
    b = {k: im + (150 if change else 0) for k, im in a.items()}
    result = ZeroGTVisualEffectVerifier().verify(
        kind="APPROACH_AND_GRASP",
        before=a,
        after=b,
        arm="right",
        uv=(300, 200),
        arrival_error_m=error,
        lift_m=0.095,
        tracking_miss_fraction=0,
        grip_feedback=grip,
        judgment=VisualVerdict(outcome, confidence, "rgb"),
    )
    assert result.prior_outcome == expected


def test_hover_waits_for_feedback_and_commit_blocks_duplicate(tmp_path, monkeypatch):
    controller = HybridPolicy(EDGE, tmp_path)
    controller.reset()
    pick = dict(
        primitive="Pick",
        arm="left",
        u=350,
        v=450,
        end_u=350,
        end_v=450,
        height_mm=40,
        release_mm=65,
        yaw_deg=0,
    )
    answers = iter(
        [
            pick,
            dict(dx=0, dy=0, dz=0, dyaw=0, confidence=0.9),
            dict(outcome="succeeded", confidence=0.95, evidence="held"),
            pick,
        ]
    )

    def respond(request):
        assert request.url.host == "127.0.0.1" and request.url.port == 18234
        assert json.loads(request.content)["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(next(answers))}}]}
        )

    monkeypatch.setenv("OMLX_API_KEY", "fixture")
    controller.brain.local = OMLXPlanner(transport=httpx.MockTransport(respond))

    def observe(state, v):
        controller.update_obs(
            dict(
                state=state,
                instruction="lift an item",
                vision={c: {"color": np.full((480, 640, 3), v, np.uint8)} for c in CAMERAS},
            )
        )

    from bigsmall_harness.integrations.robodojo.policy import action_dict

    observe(action_dict(STATE), 0)
    for n in range(7):
        actions = controller.get_action()
        if not n:
            assert controller.stats["vlm_calls"] == 1
            with pytest.raises(RuntimeError):
                controller.get_action()
        for frame in actions:
            observe(frame, 20 * (n + 1))
    assert controller.stats["verified_subgoals"] == 1
    assert controller.stats["g4_duplicate_blocks"] == 1
    assert [b["kind"] for b in controller.stats["blocks"]][:6] == [
        "hover",
        "align",
        "descend",
        "close",
        "settle",
        "lift",
    ]


@pytest.mark.parametrize(
    "signal",
    [
        dict(failure=True),
        dict(misses=2),
        dict(transition=True),
        dict(confidence=0.2),
        dict(stalled=True),
    ],
)
def test_online_escalation_and_quota(signal):
    cfg = Options.model_validate(yaml.safe_load(ADAPT.read_text()))
    signals = Signals(initial=False, **signal)
    assert route(cfg, 0, "plan", "", Signals()).tier == "cloud"
    assert route(cfg, 1, "plan", "", signals).tier == "cloud"
    for role in ("verify", "align"):
        assert route(cfg, 1, role, "", signals).tier == "local"
    assert route(cfg, 7, "plan", "", signals).tier == "local"


def test_local_route_cannot_send_or_charge(tmp_path, monkeypatch):
    cfg = Options.model_validate(yaml.safe_load(ADAPT.read_text()))

    def reply(request):
        assert str(request.url) == "http://127.0.0.1:18234/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setenv("OMLX_API_KEY", "fixture")
    planner = Planner(
        cfg, tmp_path, local=OMLXPlanner(transport=httpx.MockTransport(reply)), root=tmp_path
    )
    decision = route(cfg, 1, "align", "", Signals())
    info = {}
    assert planner.request(decision, "align", "s", "p", ["view"], {}, info) == "{}"
    assert info["cloud_cost_nusd"] == planner.cloud_http == 0
    with pytest.raises(BudgetDenied):
        planner._paid(decision, "align", [], 1, info)
    assert not list(tmp_path.iterdir())


def test_probe_flag_and_durable_limits(tmp_path, monkeypatch):
    path = tmp_path / "cloud_budget.sqlite3"
    ledger = ResponsesLedger(path)
    monkeypatch.delenv("BIGSMALL_VLM_ALLOW_PAID_CALL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    def reply(request):
        assert json.loads(request.content)["max_output_tokens"] <= 32
        return httpx.Response(
            200,
            json=dict(
                model=MODEL, service_tier="default", usage=dict(input_tokens=10, output_tokens=32)
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        with pytest.raises(BudgetDenied):
            probe(ledger, client)
        monkeypatch.setenv("BIGSMALL_VLM_ALLOW_PAID_CALL", "true")
        assert probe(ledger, client) == 200
        with pytest.raises(BudgetDenied):
            probe(ResponsesLedger(path), client)
    assert export(ledger)["charged_nusd"] == token_cost_nusd(10, 32) < 10_000_000
    assert MAX_REQUEST * 25 + token_cost_nusd(256, 32) < SMOKE_CAP_NUSD
    for cap, phase in [
        (SMOKE_CAP_NUSD, "smoke"),
        (SOFT_CAP_NUSD, "formal"),
        (HARD_CAP_NUSD, "formal"),
    ]:
        with pytest.raises(BudgetDenied):
            precheck(ledger, cap, phase)
    ledger.reserve(
        phase="formal", run_id="one", case_id="a", counted_input_tokens=50, output_bound=16
    )
    with pytest.raises(BudgetDenied):
        precheck(ResponsesLedger(path), 1, "formal")
    with pytest.raises(BudgetDenied):
        ledger.reserve(
            phase="formal", run_id="two", case_id="b", counted_input_tokens=50, output_bound=16
        )


def test_wrist_continuity_corroborates_g4_without_reading_confidential_state():
    inputs = dict(
        kind="APPROACH_AND_GRASP",
        arm="left",
        uv=(320, 240),
        arrival_error_m=0.002,
        lift_m=0.095,
        tracking_miss_fraction=0.0,
        grip_feedback=0.035,
        before={c: np.zeros((480, 640, 3), np.uint8) for c in CAMERAS},
        after={c: np.full((480, 640, 3), 200, np.uint8) for c in CAMERAS},
        judgment=VisualVerdict("uncertain", 0.5, "occlusion"),
        occupancy=0.25,
        overlap=0.81,
    )
    verifier = ZeroGTVisualEffectVerifier()
    assert verifier.verify(**inputs).prior_outcome == "succeeded"
    inputs.update(
        overlap=0.25, grip_feedback=0.0, judgment=VisualVerdict("succeeded", 0.95, "held")
    )
    assert verifier.verify(**inputs).prior_outcome == "failed"
    inputs.update(overlap=0.94, grip_feedback=0.05, lift_m=0.006)
    assert verifier.verify(**inputs).prior_outcome == "failed"


def test_cloud_gate_is_fail_closed_on_ambiguous_probe(tmp_path, monkeypatch):
    ledger = ResponsesLedger(tmp_path / "cloud_budget.sqlite3")
    monkeypatch.setenv("BIGSMALL_VLM_ALLOW_PAID_CALL", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))) as client:
        assert probe(ledger, client) == 403
        with pytest.raises(BudgetDenied):
            probe(ledger, client)
    evidence = export(ledger)
    assert evidence["pending"] == 1 and evidence["charged_nusd"] == 0
    assert 0 < evidence["committed_nusd"] < 10_000_000


def test_size_matrix_preregisters_complete_equal_groups(monkeypatch):
    monkeypatch.syspath_prepend(str(CFG.parents[1] / "scripts"))
    from v17_matrix import size_matrix

    for n in range(5):
        assert size_matrix(100_000_000, SOFT_CAP_NUSD - n * 480_000_000) == (n, 120_000_000)
    with pytest.raises(BudgetDenied):
        size_matrix(0, 0)


def test_online_relations_use_mobile_image_anchors_and_semantic_order():
    from bigsmall_harness.integrations.robodojo.actions import (
        Transfer,
        geometry_proposals,
        resolve_relation,
    )
    from bigsmall_harness.integrations.robodojo.servo import Patch

    for offset in [0, 25, 70]:
        peers = [Patch("purple", x + offset, 182, 52, 45, 1650) for x in [103, 245, 391]]
        tiny = [Patch("green", p.u + 4, 239, 16, 16, 176) for p in peers]
        pairs = geometry_proposals(peers + tiny, None)
        assert len(pairs["Enclose"]) == 3 and len(pairs["Stack"]) == 2
        assert all(p == peers[1] for _, p in pairs["Stack"])
        c = Transfer(
            primitive="Enclose",
            arm="left",
            u=25,
            v=30,
            end_u=0,
            end_v=0,
            height_mm=90,
            release_mm=35,
            yaw_deg=22,
        )
        plan = resolve_relation(c, pairs, "right to left")
        assert (plan.u, plan.v) == peers[-1].grid()
        assert (plan.end_u, plan.end_v) == tiny[-1].grid()
        assert plan.arm == "right" and plan.primitive == "Pick"
        assert resolve_relation(c, geometry_proposals(peers, None), "") is None
        assert resolve_relation(c.model_copy(update=dict(primitive="Pick")), pairs, "").u == 25


def test_frame_ik_audit_is_an_offline_diagnostic():
    verifier = ZeroGTVisualEffectVerifier()
    assert verifier.audit_ik([True, True, False, True], 0, 2) == dict(
        calls=4, rejected=1, rejection_rate=0.25, over_threshold=True
    )
    with pytest.raises(ValueError):
        verifier.audit_ik([True], 0, 1)


def test_complete_smoke_gate_and_call_reduction(monkeypatch):
    monkeypatch.syspath_prepend(str(CFG.parents[1] / "scripts"))
    from v17_matrix import smoke_gate

    finished = dict(
        steps=800,
        episode={"success": False},
        exit_code=0,
        vlm_calls=12,
        transport_errors=0,
        parse_errors=0,
        cloud_calls=0,
        cloud_cost_nusd=0,
    )
    cloud = dict(finished, cloud_calls=12, cloud_cost_nusd=90000000)
    router = dict(finished, cloud_calls=3, cloud_cost_nusd=20000000)
    assert smoke_gate([finished, cloud, router], 110000000)
    assert not smoke_gate([finished, cloud, router], 500000001)
    assert not smoke_gate([finished, cloud, dict(router, cloud_calls=11)], 110000000)
    assert not smoke_gate(
        [finished, dict(cloud, parse_errors=1), dict(router, transport_errors=1)], 110000000
    )
    assert not smoke_gate([dict(finished, steps=364), cloud, router], 110000000)
    assert smoke_gate(
        [dict(finished, steps=364, episode={"success": True}), cloud, router], 110000000
    )
