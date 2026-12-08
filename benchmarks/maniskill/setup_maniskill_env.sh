#!/usr/bin/env bash
set -euo pipefail
# Isolated ManiSkill3 profile; do not mutate the main harness venv.
ROOT="${1:-.envs/maniskill3}"
python3 -m venv "$ROOT"
"$ROOT/bin/pip" install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
"$ROOT/bin/pip" install -q -i https://pypi.tuna.tsinghua.edu.cn/simple mani-skill
echo "ManiSkill3 installed at $ROOT; set BIGSMALL_MANISKILL_PYTHON=$ROOT/bin/python"
