#!/usr/bin/env bash
# Build only the CPU policy-server environment. XPolicyLab and RoboDojo are existing checkouts.
set -euo pipefail
policy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench=$(cd "$policy_dir/../../.." && pwd)
venv="${bench%/*}/.venv-policy-server"
base=${BIGSMALL_BASE_PYTHON:-"$HOME/文档/ChatGPT/BIGsmall-Harness/.venv/bin/python"}
"$base" -m venv --without-pip "$venv"
site_dir=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$base" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$site_dir/harness_base.pth"
"$base" -m pip --python "$venv/bin/python" install --no-deps \
    'h5py==3.16.0' 'msgpack==1.2.4' 'msgpack-numpy==0.4.8'
