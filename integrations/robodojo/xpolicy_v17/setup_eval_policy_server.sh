#!/usr/bin/env bash
set -euo pipefail
policy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
xpl=$(cd "$policy_dir/../.." && pwd)
bench=$(dirname "$xpl")
harness=${BIGSMALL_HARNESS_ROOT:?}
python_bin=${BIGSMALL_POLICY_PYTHON:-"${bench%/*}/.venv-policy-server/bin/python"}
export PYTHONPATH="$harness/src:$bench:${bench%/*}/runtime/policy-server-deps:$xpl"
export CUDA_VISIBLE_DEVICES="" NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
[[ "$5" == ee && "${EVAL_ENV_TYPE:-sim}" == sim ]] || exit 2
set -a
source "$HOME/.config/bigsmall_harness/omlx.env"
if [[ "${BIGSMALL_V17_PHASE:-}" =~ ^(smoke|formal)$ && "${BIGSMALL_VLM_ALLOW_PAID_CALL:-}" == true ]]; then
    source "$HOME/.config/bigsmall_harness/openai.env"
else
    unset OPENAI_API_KEY BIGSMALL_VLM_ALLOW_PAID_CALL
fi
set +a
exec "$python_bin" "$xpl/setup_policy_server.py" --config_path "$policy_dir/deploy.yml" \
    --overrides port="$9" host=localhost env_cfg_type="$4" action_type=ee \
    agent_config="${BIGSMALL_AGENT_CONFIG:?}" telemetry_dir="${BIGSMALL_TELEMETRY_DIR:?}"
