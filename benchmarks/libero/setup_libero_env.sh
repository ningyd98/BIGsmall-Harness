#!/usr/bin/env bash
# Reproducible isolated Python 3.11 environment for LIBERO / LIBERO-PRO / LIBERO-Long++.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${ROOT}/.envs/libero"
ASSETS_DIR="${ROOT}/.envs/libero-assets"
MAMBA_BIN="${BIGSMALL_MAMBA_EXE:-${ROOT}/../BIGsmall/cache/micromamba/bin/micromamba}"
CONDA_CHANNEL="${BIGSMALL_CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
PIP_INDEX="${BIGSMALL_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
HF_MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"
ASSETS_REVISION="3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f"

if [[ ! -x "${MAMBA_BIN}" ]]; then
  echo "micromamba not found at ${MAMBA_BIN}" >&2
  exit 1
fi

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  echo "[1/3] Creating isolated Python 3.11 environment at ${ENV_DIR}..."
  "${MAMBA_BIN}" create -y -p "${ENV_DIR}" python=3.11 pip --override-channels -c "${CONDA_CHANNEL}"
fi

echo "[2/3] Installing MuJoCo 3.1.6, robosuite 1.4.1, bddl, PyTorch, LIBERO 0.1.1, and protocol deps..."
"${ENV_DIR}/bin/pip" install -i "${PIP_INDEX}" \
  "numpy==1.26.4" \
  "mujoco==3.1.6" \
  "robosuite==1.4.1" \
  "bddl==1.0.1" \
  "easydict==1.9" \
  "cloudpickle==2.1.0" \
  "gym==0.25.2" \
  "gymnasium==0.29.1" \
  "omegaconf==2.3.0" \
  "hydra-core==1.3.2" \
  "einops>=0.6" \
  "h5py>=3.10" \
  "matplotlib>=3.8" \
  "opencv-python-headless>=4.10" \
  "imageio>=2.31" \
  "thop" \
  "torchvision" \
  "future" \
  "huggingface_hub>=0.24" \
  "pydantic>=2.6" \
  "pyyaml>=6.0" \
  "pillow>=10" \
  "httpx>=0.27"

"${ENV_DIR}/bin/pip" install --no-deps -i "${PIP_INDEX}" "libero==0.1.1"

echo "[3/3] Downloading pinned RLinf/LIBERO-assets (${ASSETS_REVISION}) and initializing config..."
echo "N" | HF_ENDPOINT="${HF_MIRROR}" "${ENV_DIR}/bin/python" - <<PY
import pathlib, shutil
from huggingface_hub import snapshot_download
import libero.libero as libero_pkg

dst = pathlib.Path("${ASSETS_DIR}").resolve()
dst.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="RLinf/LIBERO-assets",
    repo_type="dataset",
    revision="${ASSETS_REVISION}",
    local_dir=str(dst),
    token=False,
)
shutil.rmtree(dst / ".cache", ignore_errors=True)
pkg_assets = pathlib.Path(libero_pkg.__file__).parent / "assets"
if pkg_assets.is_symlink() or pkg_assets.is_file():
    pkg_assets.unlink()
elif pkg_assets.is_dir():
    shutil.rmtree(pkg_assets)
pkg_assets.symlink_to(dst)
print("LIBERO_ASSETS_READY", len(list(dst.rglob("*"))))
PY

MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "${ENV_DIR}/bin/python" -c \
  "import mujoco, robosuite; from libero.libero import benchmark; b = benchmark.get_benchmark_dict()['libero_spatial'](); print('LIBERO_READY', mujoco.__version__, b.get_num_tasks())"
