# BIGsmall-Harness EE policy

Copy this directory to `RoboDojo/XPolicyLab/policy/bigsmall_harness/` within the Stage 1 installation. From that directory, run `bash install.sh` to build a Python 3.12 CPU server using the existing Harness virtual environment and the Stage 1 websocket 14.2 overlay. Set `BIGSMALL_HARNESS_ROOT` if the v1.6 worktree has a different path. The simulator uses the original RoboDojo environment.

The adapter evaluates one dual-X5 environment at a time using 16-value absolute EE targets. The policy calls the Mac oMLX service through the local tunnel and loads the key from the configured shell environment file. A checkpoint tag labels the official output directory. All visual weights reside on the Mac.

From the activated RoboDojo checkout, run the calibration as follows.

```bash
export BIGSMALL_PROBE_MODE=true
export BIGSMALL_TELEMETRY_DIR="$HOME/文档/ChatGPT/BIGsmall-Harness-v16-robodojo/results/v16_robodojo"
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/bigsmall_harness \
  --task stack_bowls --ckpt v16_probe --env-cfg arx_x5_16gb --action-type ee \
  --policy-env RoboDojo --eval-env RoboDojo --eval-num 1
```

For closed-loop inference set `BIGSMALL_PROBE_MODE=false`, set `BIGSMALL_AGENT_CONFIG` to the absolute full or raw YAML path, and use a fresh output directory and checkpoint tag for each episode. The single-episode client writes aggregate solver return-status counts to `client_ik.json`. The policy receives only RGB, the instruction and robot state.
