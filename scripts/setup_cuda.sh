#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "warning: nvidia-smi not found; install the NVIDIA driver before using CUDA" >&2
fi

if [ ! -d .venv-gpu ]; then
  uv venv --python 3.11 .venv-gpu
fi

uv pip install \
  --python .venv-gpu/bin/python \
  --index-url "$CUDA_INDEX" \
  --extra-index-url https://pypi.org/simple \
  torch numpy

.venv-gpu/bin/python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
