"""XPolicyLab single-environment deployment with official per-frame observations."""

import os
from contextlib import nullcontext
from pathlib import Path

import yaml
from XPolicyLab.utils.action_chunks import validate_action_chunk

from .ik_status import count_solver_status


def eval_one_episode(TASK_ENV, model_client):
    directory = os.environ.get("BIGSMALL_TELEMETRY_DIR")
    counter = (
        count_solver_status(TASK_ENV.robot_manager, directory)
        if directory and hasattr(TASK_ENV, "robot_manager")
        else nullcontext()
    )
    with counter:
        _run_episode(TASK_ENV, model_client)


def _run_episode(TASK_ENV, model_client):
    # The pinned simulation client reconstructs deploy_cfg and omits action_type.
    # Bind our declared wire schema before the shared validator chooses its default.
    with Path(__file__).with_name("deploy.yml").open(encoding="utf-8") as config:
        action_type = yaml.safe_load(config)["action_type"]
    configured = getattr(TASK_ENV, "action_type", None) or TASK_ENV.deploy_cfg.get("action_type")
    if action_type != "ee" or configured not in (None, action_type):
        raise ValueError("inconsistent EE deployment metadata")
    TASK_ENV.action_type = action_type
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)
        for index, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or index + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
    model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
    model_client.call(func_name="finish")
