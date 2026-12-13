"""Single-environment EE inference on the CPU policy server."""

import os
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_action_dim


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        if (
            model_cfg["action_type"] != "ee"
            or get_action_dim(model_cfg["env_cfg_type"], "ee") != 16
        ):
            raise ValueError("this adapter requires dual-arm 16D EE control")
        directory = Path(model_cfg["telemetry_dir"])
        if os.getenv("BIGSMALL_V17_PHASE") == "c2":
            from bigsmall_harness.integrations.robodojo.vla_hybrid import VLAEpisodePolicy

            self.model = VLAEpisodePolicy(model_cfg["agent_config"], directory)
        else:
            from bigsmall_harness.integrations.robodojo.hybrid import HybridPolicy

            self.model = HybridPolicy(model_cfg["agent_config"], directory)

    def reset(self):
        self.model.reset()

    def update_obs(self, obs):
        self.model.update_obs(obs)

    def get_action(self):
        return self.model.get_action()

    def finish(self):
        self.model.finish()
