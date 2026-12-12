import base64
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from bigsmall_harness.integrations.robodojo.omlx_planner import (
    _DECODER,
    _SYSTEM,
    CAMERAS,
    OMLXPlanner,
    encode_views,
    parse_decision,
)
from bigsmall_harness.integrations.robodojo.policy import BigSmallRoboDojoPolicy
from bigsmall_harness.integrations.robodojo.primitives import (
    TIP_FROM_LINK6_M,
    interpolate,
    trajectory,
)

AGENTS = Path(__file__).parents[1] / "configs/agents"
FULL = AGENTS / "v16_robodojo_bigsmall_full.yaml"
RAW = AGENTS / "v16_robodojo_raw_vlm.yaml"
STATE = np.array([-0.22, -0.12, 1.01, 1, 0, 0, 0, 1, 0.22, -0.12, 1.01, 1, 0, 0, 0, 1])


def observation():
    rgb = {
        k: {"color": np.full((480, 640, 3), c, dtype=np.uint8)}
        for k, c in zip(CAMERAS, ((120, 30, 10), (20, 180, 30), (10, 25, 190)), strict=True)
    }
    return {
        "vision": rgb,
        "instruction": "move the visible red piece",
        "state": {
            "left_ee_pose": STATE[:7],
            "left_ee_joint_state": STATE[7:8],
            "right_ee_pose": STATE[8:15],
            "right_ee_joint_state": STATE[15:16],
        },
    }


def test_configs_differ_by_the_four_booleans_only():
    full, raw = (yaml.safe_load(p.read_text()) for p in (FULL, RAW))
    assert full.pop("model") == raw.pop("model") == "Qwen3.5-9B-MLX-4bit"
    assert (
        full.keys()
        == raw.keys()
        == {
            "enable_gate",
            "enable_recovery",
            "enable_safety_shield",
            "enable_context_compression",
        }
    )
    assert all(v is True for v in full.values())
    assert all(v is False for v in raw.values())


@pytest.mark.parametrize("config,previous_views", [(FULL, 1), (RAW, 3)])
def test_three_camera_wire_usage_and_partial_final_block(
    tmp_path,
    monkeypatch,
    config,
    previous_views,
):
    monkeypatch.setenv("OMLX_API_KEY", "fixture-only")
    monkeypatch.setenv("BIGSMALL_TELEMETRY_DIR", str(tmp_path))
    requests = []

    def reply(request):
        assert str(request.url) == "http://127.0.0.1:18234/v1/chat/completions"
        data = json.loads(request.content)
        assert data["model"] == "Qwen3.5-9B-MLX-4bit"
        assert data["chat_template_kwargs"] == {"enable_thinking": False}
        assert data["chat_template_kwargs"]["enable_thinking"] is False
        assert data["max_tokens"] == 220
        assert data["response_format"]["type"] == "json_schema"
        assert data["response_format"]["json_schema"]["strict"] is True
        content = data["messages"][-1]["content"]
        assert content[0]["type"] == "text"
        assert "move the visible red piece" in content[0]["text"]
        urls = [p["image_url"]["url"] for p in content[1:]]
        assert len(urls) == (3 if not requests else 3 + previous_views)
        for url in urls[:-3]:
            assert Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).size == (160, 120)
        for i, url in enumerate(urls[-3:]):
            assert url.startswith("data:image/jpeg;base64,")
            im = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
            assert im.size == ((384, 288) if i == 0 else (224, 168))
            assert np.asarray(im)[im.height // 3, im.width // 3].argmax() == i
        requests.append(len(urls))
        text = '```json\n{"primitive":"ADJUST_EE_DELTA","arm":"left","dx":0.05,' + (
            '"dy":0,"dz":0,"dyaw_deg":5,"gripper":1}\n```'
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 125, "completion_tokens": 30, "total_tokens": 155},
            },
        )

    policy = BigSmallRoboDojoPolicy(
        config, tmp_path / "ignored", planner=OMLXPlanner(transport=httpx.MockTransport(reply))
    )
    assert list(tmp_path.iterdir()) == []
    policy.reset()
    obs = observation()
    policy.update_obs(obs)
    first = policy.get_action()
    for frame in first:
        obs["state"] = frame
        policy.update_obs(obs)
    second = policy.get_action()
    for frame in second[:2]:
        obs["state"] = frame
        policy.update_obs(obs)
    policy.on_trial_end()
    paths = list(tmp_path.glob("episode-*.json"))
    assert len(paths) == 1
    raw_text = paths[0].read_text()
    assert "data:image" not in raw_text and "fixture-only" not in raw_text
    result = json.loads(raw_text)
    assert result["status"] == "ended"
    assert result["vlm_calls"] == result["vlm_responses"] == 2
    assert result["images_sent_count"] == sum(requests)
    assert result["prompt_tokens"] == 250 and result["completion_tokens"] == 60
    assert result["cloud_cost_usd"] == result["parse_errors"] == result["inference_errors"] == 0
    assert result["ee_actual_distance_m"]["left"] > 0.05
    assert result["ee_actual_distance_m"]["right"] < 1e-6
    assert result["blocks"][-1]["observed_steps"] == 2
    assert result["observed_frames"] == 1 + len(first) + 2


@pytest.mark.parametrize(
    "response",
    [
        '{"primitive":"WAIT","arm":"left"}',
        '{"primitive":"APPROACH_AND_GRASP","u_norm":1001,"v_norm":3,"z_offset_m":0,"yaw_deg":0}',
        '{"primitive":"ADJUST_EE_DELTA","arm":"left","dx":"0","dy":0,"dz":0,"dyaw_deg":0,"gripper":0}',
        '{"primitive":"INVENTED"}',
    ],
)
def test_reject_malformed_plans(response):
    with pytest.raises(ValidationError):
        parse_decision(response)


@pytest.mark.parametrize(
    "model,fields,extra",
    [
        ("Pick", ("u_norm", "v_norm"), {"z_offset_m": 0.04, "yaw_deg": 0}),
        ("Place", ("u_norm", "v_norm"), {"z_release_m": 0.04, "yaw_deg": 0}),
        ("Slide", ("start_u", "start_v", "end_u", "end_v"), {"z_m": 0.04}),
    ],
)
def test_all_head_coordinates_are_strict_bounded_integers(model, fields, extra):
    schema = _DECODER.json_schema()["$defs"][model]
    properties = schema["properties"]
    valid = {"primitive": properties["primitive"]["const"], **extra}
    valid.update({key: (i % 2) * 1000 for i, key in enumerate(fields)})
    plan = parse_decision(json.dumps(valid))
    for key in fields:
        assert key in schema["required"]
        field = properties[key]
        assert (field["type"], field["minimum"], field["maximum"]) == ("integer", 0, 1000)
        assert type(getattr(plan, key)) is int
        for invalid in (0.45, 420.0, "420", True, -1, 1001):
            with pytest.raises(ValidationError):
                parse_decision(json.dumps({**valid, key: invalid}))


def test_prompt_has_one_valid_integer_example():
    assert "u_norm/v_norm are INTEGERS 0..1000 (NEVER 0..1 decimals)" in _SYSTEM
    (example,) = [line for line in _SYSTEM.splitlines() if line.startswith("{")]
    plan = parse_decision(example)
    assert (plan.u_norm, plan.v_norm) == (420, 560)


def test_head_jpeg_grid_uses_the_whole_normalized_frame():
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    url = encode_views(dict.fromkeys(CAMERAS, black))[0]
    head = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
    assert head.size == (384, 288)
    luminance = np.asarray(head.convert("L"))
    for u in (250, 500, 750):
        x = round((head.width - 1) * u / 1000)
        assert (luminance[:18, x - 14 : x + 14] > 140).sum() > 30
        for v in (250, 500, 750):
            y = round((head.height - 1) * v / 1000)
            assert (luminance[y - 9 : y + 9, :30] > 140).sum() > 30
            assert luminance[y, x] > 140


@pytest.mark.parametrize(
    "kind,fields",
    [
        ("APPROACH_AND_GRASP", {"u_norm": 240, "v_norm": 600, "z_offset_m": 0.03, "yaw_deg": 35}),
        ("MOVE_AND_PLACE", {"u_norm": 240, "v_norm": 600, "z_release_m": 0.03, "yaw_deg": -20}),
        (
            "PUSH_OR_SLIDE",
            {"start_u": 240, "start_v": 500, "end_u": 280, "end_v": 550, "z_m": 0.03},
        ),
    ],
)
def test_primitive_native_coordinates_and_quaternion(kind, fields):
    path = trajectory(parse_decision(json.dumps({"primitive": kind, **fields})), STATE, STATE)
    assert path.arm == "left"
    assert path.target_xy[0] < 0
    assert path.waypoints[1][2] == pytest.approx(0.76 + 0.03 + TIP_FROM_LINK6_M)
    for wp in path.waypoints:
        out = interpolate(STATE, path.arm, wp)
        np.testing.assert_allclose(out[:, 8:], np.tile(STATE[8:], (len(out), 1)))
        np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1)
        assert np.all((out[:, 7] >= 0) & (out[:, 7] <= 1))


def test_failed_gateway_is_counted_without_image_receipt(tmp_path, monkeypatch):
    monkeypatch.delenv("BIGSMALL_TELEMETRY_DIR", raising=False)
    monkeypatch.delenv("OMLX_API_KEY", raising=False)

    def forbidden(_):
        pytest.fail("missing key should fail before networking")

    policy = BigSmallRoboDojoPolicy(
        FULL, tmp_path, planner=OMLXPlanner(transport=httpx.MockTransport(forbidden))
    )
    policy.reset()
    policy.update_obs(observation())
    chunk = policy.get_action()
    assert all(np.allclose(frame["left_ee_pose"], STATE[:7]) for frame in chunk)
    assert policy.stats["inference_errors"] == 1
    assert policy.stats["images_sent_count"] == 0
    assert policy.stats["images_attempted_count"] == 3


@pytest.mark.parametrize(
    "config,expected_action", [(FULL, "REPLAN_HOLD"), (RAW, "APPROACH_AND_GRASP")]
)
def test_completed_grasp_resubmission_through_controller(
    config, expected_action, tmp_path, monkeypatch
):
    monkeypatch.setenv("OMLX_API_KEY", "fixture-only")
    monkeypatch.delenv("BIGSMALL_TELEMETRY_DIR", raising=False)
    calls = 0

    def reply(request):
        nonlocal calls
        schema = json.loads(request.content)["response_format"]
        assert schema["type"] == "json_schema" and schema["json_schema"]["strict"] is True
        pick = {
            "primitive": "APPROACH_AND_GRASP",
            "u_norm": 360,
            "v_norm": 510,
            "z_offset_m": 0.03,
            "yaw_deg": 0,
            "prior_outcome": "verified" if calls else "uncertain",
        }
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(pick)}}]})

    policy = BigSmallRoboDojoPolicy(
        config, tmp_path, planner=OMLXPlanner(transport=httpx.MockTransport(reply))
    )
    policy.reset()
    obs = observation()
    policy.update_obs(obs)
    for i in range(4):
        commands = policy.get_action()
        assert policy.stats["blocks"][-1]["kind"] == "APPROACH_AND_GRASP"
        # Visible evidence varies after each leg. The next interpreted VLM verdict supplies
        # the separate semantic evidence required by the ledger.
        obs["vision"]["cam_head"]["color"][100:240, 100:240] = 40 * (i + 1)
        for frame in commands:
            obs["state"] = frame
            policy.update_obs(obs)
    assert calls == 1
    policy.get_action()
    assert calls == 2
    assert policy.stats["blocks"][-1]["kind"] == expected_action
    assert policy.stats["verified_subgoals"] == int(config == FULL)
    assert policy.stats["completed_resubmissions"] == 1
    assert policy.stats["duplicate_dispatches"] == (config == RAW)
    policy.finish()


def test_failed_empty_place_dispatches_next_grasp_and_protects_verified_pick(tmp_path, monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "fixture-only")
    monkeypatch.delenv("BIGSMALL_TELEMETRY_DIR", raising=False)
    place = {
        "primitive": "MOVE_AND_PLACE",
        "arm": "left",
        "u_norm": 420,
        "v_norm": 560,
        "z_release_m": 0.08,
        "yaw_deg": 0,
    }
    pick = {
        "primitive": "APPROACH_AND_GRASP",
        "arm": "left",
        "u_norm": 360,
        "v_norm": 510,
        "z_offset_m": 0.03,
        "yaw_deg": 0,
    }
    decisions = iter(
        [place, {**pick, "prior_outcome": "failed"}, {**pick, "prior_outcome": "verified"}]
    )
    prompts = []

    def reply(request):
        prompts.append(json.loads(request.content)["messages"][-1]["content"][0]["text"])
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(next(decisions))}}]}
        )

    policy = BigSmallRoboDojoPolicy(
        FULL, tmp_path, planner=OMLXPlanner(transport=httpx.MockTransport(reply))
    )
    policy.reset()
    obs = observation()
    policy.update_obs(obs)
    for i in range(8):
        commands = policy.get_action()
        expected = "MOVE_AND_PLACE" if i < 4 else "APPROACH_AND_GRASP"
        assert policy.stats["blocks"][-1]["kind"] == expected
        if i < 4:
            assert all(frame["left_ee_joint_state"][0] == 1 for frame in commands)
        if i == 4:
            assert policy.stats["vlm_calls"] == policy.stats["manipulation_dispatches"] == 2
            assert policy.stats["g4_recoveries"] == 1
            assert policy.stats["middleware_holds"] == 0
        if i == 6:
            assert commands[-1]["left_ee_joint_state"][0] == 0
        obs["vision"]["cam_head"]["color"][100:240, 100:240] = 25 * (i + 1)
        for frame in commands:
            obs["state"] = frame
            policy.update_obs(obs)

    policy.get_action()
    assert "Repair only the failed step MOVE_AND_PLACE" in prompts[2]
    assert policy.stats["blocks"][-1]["kind"] == "REPLAN_HOLD"
    assert policy.stats["verified_subgoals"] == policy.stats["g4_duplicate_blocks"] == 1
    assert policy.stats["manipulation_dispatches"] == 2
    assert policy.stats["duplicate_dispatches"] == 0
    assert policy.stats["middleware_holds"] == 1
    policy.finish()
