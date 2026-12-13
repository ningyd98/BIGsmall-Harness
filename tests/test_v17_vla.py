"""Real backend, fake stdio and inference. Unit tests never load weights or use the network."""

import json
import os
import time
from collections import deque

import httpx
import numpy as np
import pytest

from bigsmall_harness.integrations.robodojo.omlx_planner import CAMERAS, OMLXPlanner
from bigsmall_harness.integrations.robodojo.policy import action_dict
from bigsmall_harness.integrations.robodojo.vla_hybrid import (
    VLAEpisodePolicy,
    detect_stall,
    read_bytes,
)


def test_isolated_communication_deadline_and_eof():
    read, write = os.pipe()
    try:
        os.write(write, b"abcd")
        assert read_bytes(read, 3, time.monotonic() + 1) == b"abc"
        with pytest.raises(TimeoutError):
            read_bytes(read, 2, time.monotonic() - 1)
    finally:
        os.close(write)
        os.close(read)


def test_stagnation_detector_requires_history():
    assert detect_stall(deque([np.zeros(6)] * 3)) == ""
    assert detect_stall(deque([np.zeros(6)] * 4)) == "immobile"
    assert detect_stall(deque(np.full(6, x) for x in [0, 0.05, -0.05, 0])) == "oscillation"
    assert not detect_stall(deque(np.full(6, x) for x in [0, 0.04, 0.07, 0.1]))


@pytest.mark.parametrize("hybrid", [False, True])
def test_common_shield_and_triggered_reprompt_only(tmp_path, monkeypatch, hybrid):
    path = tmp_path / "agent.yaml"
    mode = "hybrid_vla_bigsmall" if hybrid else "raw_vla_openloop"
    path.write_text(f"mode: edge\nvla_mode: {mode}\n")
    policy = VLAEpisodePolicy(path, tmp_path)
    policy.reset()
    calls = []
    state = np.array([-0.2, -0.2, 0.95, 1, 0, 0, 0, 1, 0.2, -0.2, 0.95, 1, 0, 0, 0, 1])
    views = {c: dict(color=np.zeros((480, 640, 3), np.uint8)) for c in CAMERAS}

    def fake(prompt, images, ee):
        assert images.shape == (3, 480, 640, 3) and str(ee.dtype) == "float32"
        calls.append(prompt)
        chunk = np.tile(state, (2, 1))
        chunk[0, 8] += 0.1
        return chunk

    def respond(req):
        assert req.url.host == "127.0.0.1"
        text = json.dumps(dict(subgoal="recenter the hand", retract=False))
        return httpx.Response(200, json=dict(choices=[dict(message=dict(content=text))]))

    monkeypatch.setenv("OMLX_API_KEY", "fixture")
    monkeypatch.setattr(policy.fast, "_exchange", fake)
    policy.local.local = OMLXPlanner(transport=httpx.MockTransport(respond))
    sample = dict(state=action_dict(state), vision=views, instruction="move the item")
    policy.update_obs(sample)
    for i in range(4):
        actions = policy.get_action()
        assert abs(actions[0]["right_ee_pose"][0] - 0.2) <= 0.025001
        if i < 3:
            assert policy.stats["vlm_calls"] == 0
        for _ in actions:
            policy.update_obs(sample)
    policy.finish()
    assert policy.stats["vlm_calls"] == int(hybrid)
    assert policy.stats["stall_events"] == 1
    assert policy.stats["cloud_cost_nusd"] == 0
    assert policy.stats["safety_clips"] >= 4
    assert calls[-1] == ("recenter the hand" if hybrid else "move the item")
    assert policy.stats["backend_committed"] == (8 if hybrid else 0)
