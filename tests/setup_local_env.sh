#!/usr/bin/env bash
# Create the conda environment for RETFound Plus and run the smoke test.
#   bash tests/setup_local_env.sh [--weights /path/to/retfound_plus.pth]
# Environment name can be changed with ENV_NAME=myenv bash tests/setup_local_env.sh
set -eo pipefail

ENV_NAME=${ENV_NAME:-rfp}
cd "$(dirname "$0")/.."

if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found. Install Miniforge first: https://github.com/conda-forge/miniforge"
    exit 1
fi
eval "$(conda shell.bash hook)"

if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    # the paper uses Python 3.8.2; conda-forge on Apple Silicon starts at 3.8.6, so use the latest 3.8
    conda create -y -n "${ENV_NAME}" python=3.8
fi
conda activate "${ENV_NAME}"
echo "Using $(python --version) at $(which python)"

# PyTorch: the paper's version first.
# - Linux with an NVIDIA GPU: the CUDA 11.1 build (the default PyPI wheel of torch 1.9.1 is built for CUDA 10.2
#   and does not support Ampere GPUs such as the RTX 30 series, A100 or A800). Set TORCH_FIND_LINKS to use a mirror.
# - Apple Silicon Macs have no wheel for it, so fall back to the last PyTorch release that supports
#   Python 3.8 there (CPU only, for testing).
TORCH_PKGS="torch==1.9.1 torchvision==0.10.1"
TORCH_ARGS=""
if [ "$(uname -s)" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
    TORCH_PKGS="torch==1.9.1+cu111 torchvision==0.10.1+cu111"
    TORCH_ARGS="-f ${TORCH_FIND_LINKS:-https://download.pytorch.org/whl/torch_stable.html}"
fi
echo "Installing ${TORCH_PKGS} ${TORCH_ARGS}"
# shellcheck disable=SC2086
if ! python -m pip install ${TORCH_PKGS} ${TORCH_ARGS}; then
    echo ">>> torch 1.9.1 is not available on this platform, installing torch 1.13.1 for local testing"
    python -m pip install torch==1.13.1 torchvision==0.14.1
fi

REQ_TMP=$(mktemp)
grep -vE '^(torch|torchvision)==' requirements.txt > "${REQ_TMP}"
python -m pip install -r "${REQ_TMP}"
rm -f "${REQ_TMP}"

python tests/smoke_test.py "$@"
