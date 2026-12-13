#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "warning: nvidia-smi not found; install the NVIDIA driver before using CUDA" >&2
fi

cd "$REPO_ROOT"
if [ ! -d "$REPO_ROOT/.venv-gpu" ]; then
  uv venv --python 3.11 "$REPO_ROOT/.venv-gpu"
fi

# Install outside the project directory so the CPU-only [tool.uv.sources]
# configuration in pyproject.toml cannot override this CUDA index.
cd /tmp
uv pip install \
  --python "$REPO_ROOT/.venv-gpu/bin/python" \
  --index-url "$CUDA_INDEX" \
  --extra-index-url https://pypi.org/simple \
  torch numpy tokenizers

cd "$REPO_ROOT"
"$REPO_ROOT/.venv-gpu/bin/python" - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
