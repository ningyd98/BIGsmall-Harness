#!/usr/bin/env bash
set -euo pipefail
policy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
xpl=$(cd "$policy_dir/../.." && pwd)
bench=$(dirname "$xpl")
harness=${BIGSMALL_HARNESS_ROOT:-"$HOME/文档/ChatGPT/BIGsmall-Harness-v16-robodojo"}
python_bin=${BIGSMALL_POLICY_PYTHON:-"${bench%/*}/.venv-policy-server/bin/python"}
export PYTHONPATH="$harness/src:$bench:${bench%/*}/runtime/policy-server-deps:$xpl"
export CUDA_VISIBLE_DEVICES="" NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset BIGSMALL_VLM_ALLOW_PAID_CALL
case "${BIGSMALL_PROBE_MODE:-false}" in
    true|True|1) probe=True ;;
    false|False|0)
        probe=False
        set -a
        source "$HOME/.config/bigsmall_harness/omlx.env"
        set +a
        : "${OMLX_API_KEY:?Mac oMLX credential unavailable}"
        ;;
    *) echo "invalid BIGSMALL_PROBE_MODE" >&2; exit 2 ;;
esac
[[ $5 == ee ]] || { echo "EE control required" >&2; exit 2; }
exec "$python_bin" "$xpl/setup_policy_server.py" --config_path "$policy_dir/deploy.yml" \
    --overrides port="$9" host=localhost env_cfg_type="$4" action_type=ee probe_mode="$probe" \
    agent_config="${BIGSMALL_AGENT_CONFIG:-$harness/configs/agents/v16_robodojo_bigsmall_full.yaml}" \
    telemetry_dir="${BIGSMALL_TELEMETRY_DIR:-$harness/results/v16_robodojo}"
