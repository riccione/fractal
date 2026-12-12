#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs checkpoints

VARIANTS=(gpt-sdpa fsm-la-chunk gpt-hybrid-1-1 gpt-hybrid-1-3)
COMMON=(
  --stories 2000
  --batch 16
  --eval-batches 20
  --test-stories 500
  --samples 3
  --gen-tokens 200
  --bench-gen-tokens 100
  --iters 20
  --warmup 5
  --threads 6
  --device cpu
)

# Token-matched to 2,000 steps x 16 x 128 = 4.096M tokens.
uv run python -m src.compare \
  --variants "${VARIANTS[@]}" \
  --seeds 1337 1338 1339 \
  --steps 500 \
  --eval-every 125 \
  --block-size 512 \
  --checkpoint-dir checkpoints/compare_512 \
  "${COMMON[@]}" 2>&1 | tee logs/compare_512.log

uv run python -m src.compare \
  --variants "${VARIANTS[@]}" \
  --seeds 1337 \
  --steps 250 \
  --eval-every 125 \
  --block-size 1024 \
  --checkpoint-dir checkpoints/compare_1024 \
  "${COMMON[@]}" 2>&1 | tee logs/compare_1024.log
