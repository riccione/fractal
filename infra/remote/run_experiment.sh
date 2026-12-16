#!/usr/bin/env bash
set -euo pipefail

RUN_DIR=/tmp/fractal-run
OUT="$RUN_DIR/out"
STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
DATA_URL="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"

mkdir -p "$RUN_DIR" "$OUT/logs" "$OUT/reports" "$OUT/checkpoints"

cleanup_git_secrets() {
  rm -f "$HOME/.netrc" /tmp/fractal-run.netrc /tmp/fractal-run.gitkey
}

finish() {
  local code=$?
  trap - EXIT
  cleanup_git_secrets
  echo "$code" > "$RUN_DIR/status"
  touch "$RUN_DIR/done"
  exit "$code"
}
trap finish EXIT

if [ -f /tmp/fractal-run.env ]; then
  set -a
  # shellcheck disable=SC1091
  . /tmp/fractal-run.env
  set +a
fi

: "${REPO_URL:?REPO_URL is required}"
: "${REPO_BRANCH:=main}"
: "${EXPERIMENT:=all}"
: "${PROFILE:=cpu}"
: "${THREADS:=0}"
: "${SEEDS:=1337}"
: "${TOKENIZER:=char}"
: "${BPE_VOCAB_SIZE:=16384}"
: "${BPE_MIN_FREQUENCY:=1}"
: "${TARGET_BPC:=0.0}"
: "${DATA_UNIT:=tokens}"
: "${BAG_SIZE:=4}"
: "${BAG_RATIO:=0.3}"
: "${BAG_WEIGHT:=uniform}"
: "${RESEARCH_VARIANTS:=all}"
: "${PRIOR_ORDER:=4}"
: "${PRIOR_DISCOUNT:=0.75}"
: "${PRIOR_SMOOTHING:=0.1}"

TOKENIZER_ARGS=(--tokenizer "$TOKENIZER")
if [ "$TOKENIZER" = "bpe" ]; then
  TOKENIZER_ARGS+=(
    --bpe-vocab-size "$BPE_VOCAB_SIZE"
    --bpe-min-frequency "$BPE_MIN_FREQUENCY"
  )
elif [ "$TOKENIZER" != "char" ] && [ "$TOKENIZER" != "unicode" ] && [ "$TOKENIZER" != "byte" ]; then
  echo "unknown TOKENIZER: $TOKENIZER" >&2
  exit 2
fi

DATA_ARGS=(
  --data-unit "$DATA_UNIT"
  --bag-size "$BAG_SIZE"
  --bag-ratio "$BAG_RATIO"
  --bag-weight "$BAG_WEIGHT"
)

if [ -f "${GIT_NETRC:-}" ]; then
  cp "$GIT_NETRC" "$HOME/.netrc"
  chmod 600 "$HOME/.netrc"
fi

if [ -n "${GIT_SSH_KEY:-}" ] && [ -f "$GIT_SSH_KEY" ]; then
  export GIT_SSH_COMMAND="ssh -i $GIT_SSH_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
fi

export GIT_TERMINAL_PROMPT=0
git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" "$RUN_DIR/repo"
cleanup_git_secrets

cd "$RUN_DIR/repo"
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ "$PROFILE" = "gpu" ]; then
  bash scripts/setup_cuda.sh
  PYTHON="$PWD/.venv-gpu/bin/python"
else
  uv sync --frozen
  PYTHON="$PWD/.venv/bin/python"
fi

"$PYTHON" -m compileall -q src

{
  echo "profile=$PROFILE"
  echo "experiment=$EXPERIMENT"
  echo "repo=$REPO_URL"
  echo "branch=$REPO_BRANCH"
  echo "commit=$(git rev-parse HEAD)"
  echo "started_utc=$STARTED_UTC"
  date -u
  uname -a
  nproc
  lscpu
  free -h
  nvidia-smi 2>/dev/null || true
  "$PYTHON" -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
} | tee "$OUT/environment.txt"

if [ "$PROFILE" = "gpu" ]; then
  "$PYTHON" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 4)"
fi

run_pipeline() {
  local name=$1
  local seed=$2
  shift 2
  "$PYTHON" -m src.pipeline \
    "$@" "${TOKENIZER_ARGS[@]}" "${DATA_ARGS[@]}" --target-bpc "$TARGET_BPC" \
    --device auto --threads "$THREADS" --seed "$seed" \
    --out "$OUT/checkpoints/$name.pt" \
    2>&1 | tee "$OUT/logs/$name.log"
}

run_eval() {
  local name=$1
  local seed=$2
  local stories=$3
  local test_stories=$4
  "$PYTHON" -m src.evaluate \
    --checkpoint "$OUT/checkpoints/$name.pt" \
    --stories "$stories" --test-stories "$test_stories" \
    --batch 16 --eval-batches 20 --seed "$seed" \
    --samples 3 --gen-tokens 200 \
    --device auto --threads "$THREADS" \
    --report-dir "$OUT/reports" \
    2>&1 | tee "$OUT/logs/${name}_eval.log"
}

run_bench() {
  local name=$1
  local mode
  for mode in train inference; do
    "$PYTHON" -m src.bench \
      --checkpoint "$OUT/checkpoints/$name.pt" \
      --mode "$mode" --batch 16 --iters 50 --warmup 10 \
      --device auto --threads "$THREADS" \
      --report-dir "$OUT/reports" \
      2>&1 | tee "$OUT/logs/${name}_bench_${mode}.log"
  done
  "$PYTHON" -m src.bench \
    --checkpoint "$OUT/checkpoints/$name.pt" \
    --mode generate --gen-tokens 100 \
    --device auto --threads "$THREADS" \
    --report-dir "$OUT/reports" \
    2>&1 | tee "$OUT/logs/${name}_bench_generate.log"
}

run_phase1() {
  local seed name
  for seed in $SEEDS; do
    run_pipeline "gpt_s${seed}_2k" "$seed" \
      --arch gpt --stories 2000 --steps 2000 --eval-every 250 --batch 16
    run_pipeline "gpt_s${seed}_4k" "$seed" \
      --arch gpt --stories 2000 --steps 4200 --eval-every 250 --batch 16
    run_pipeline "fsm_la_s${seed}_2k" "$seed" \
      --arch fsm-la --fsm-scales 4 --fsm-decay-min 0.5 --fsm-decay-max 0.99 \
      --stories 2000 --steps 2000 --eval-every 250 --batch 16
    run_pipeline "fsm_la_s${seed}_4k" "$seed" \
      --arch fsm-la --fsm-scales 4 --fsm-decay-min 0.5 --fsm-decay-max 0.99 \
      --stories 2000 --steps 4200 --eval-every 250 --batch 16

    for name in "gpt_s${seed}_2k" "gpt_s${seed}_4k" "fsm_la_s${seed}_2k" "fsm_la_s${seed}_4k"; do
      run_eval "$name" "$seed" 2000 500
      run_bench "$name"
    done
  done
}

run_k_sweep() {
  local seed k name
  for seed in $SEEDS; do
    for k in 2 3 6; do
      name="fsm_la_k${k}_s${seed}"
      run_pipeline "$name" "$seed" \
        --arch fsm-la --fsm-scales "$k" \
        --fsm-decay-min 0.5 --fsm-decay-max 0.99 \
        --stories 2000 --steps 2000 --eval-every 250 --batch 16
      run_eval "$name" "$seed" 2000 500
      run_bench "$name"
    done
  done
}

run_data() {
  local seed name story_count test_stories
  mkdir -p data
  curl -L --fail --range 0-31457279 --max-filesize 40000000 \
    "$DATA_URL" -o data/tinystories_slice.30mb.tmp
  if [ -f data/tinystories_slice.txt ]; then
    mv data/tinystories_slice.txt data/tinystories_slice_3mb.txt
  fi
  mv data/tinystories_slice.30mb.tmp data/tinystories_slice.txt

  story_count=$("$PYTHON" - <<'PY'
from src.pipeline import extract_stories, fetch_slice

print(len(extract_stories(fetch_slice())))
PY
  )
  total_stories=$story_count
  if [ "$total_stories" -ge 20500 ]; then
    story_count=20000
  elif [ "$total_stories" -ge 10500 ]; then
    story_count=10000
  else
    echo "not enough stories in the downloaded slice: $total_stories" >&2
    exit 5
  fi
  test_stories=$("$PYTHON" - "$story_count" <<'PY'
import sys
from src.pipeline import extract_stories, fetch_slice

train_stories = int(sys.argv[1])
stories = extract_stories(fetch_slice())
print(min(500, max(0, len(stories) - train_stories)))
PY
  )
  if [ "$test_stories" -le 0 ]; then
    echo "not enough stories for a test split" >&2
    exit 5
  fi

  for seed in $SEEDS; do
    run_pipeline "gpt_data${story_count}_s${seed}_5k" "$seed" \
      --arch gpt --stories "$story_count" --steps 5000 --eval-every 250 --batch 16
    run_pipeline "fsm_la_data${story_count}_s${seed}_5k" "$seed" \
      --arch fsm-la --fsm-scales 4 --fsm-decay-min 0.5 --fsm-decay-max 0.99 \
      --stories "$story_count" --steps 5000 --eval-every 250 --batch 16
    for name in "gpt_data${story_count}_s${seed}_5k" "fsm_la_data${story_count}_s${seed}_5k"; do
      run_eval "$name" "$seed" "$story_count" "$test_stories"
      run_bench "$name"
    done
  done
}

run_probes() {
  local name=$1
  local seed=$2
  "$PYTHON" -m src.probes \
    --checkpoint "$OUT/checkpoints/$name.pt" \
    --seed "$seed" --device auto --threads "$THREADS" --json \
    > "$OUT/reports/${name}_probes.json" \
    2> "$OUT/logs/${name}_probes.log"
}

run_research() {
  local variants="${RESEARCH_VARIANTS:-all}"
  local prior_order="${PRIOR_ORDER:-4}"
  local prior_discount="${PRIOR_DISCOUNT:-0.75}"
  local prior_smoothing="${PRIOR_SMOOTHING:-0.1}"
  local stories="${STORIES:-2000}"
  local steps="${STEPS:-2000}"
  local eval_every="${EVAL_EVERY:-250}"
  local batch="${BATCH:-16}"
  local block_size="${BLOCK_SIZE:-128}"
  local test_stories="${TEST_STORIES:-500}"
  local eval_batches="${EVAL_BATCHES:-20}"

  if [ "$TOKENIZER" != "char" ] || [ "$DATA_UNIT" != "tokens" ]; then
    echo "warning: research suite always uses the char tokenizer and token unit" >&2
  fi
  PYTHONPATH="$PWD" "$PYTHON" scripts/research_cheaper.py \
    --variants $variants \
    --seeds $SEEDS \
    --stories "$stories" \
    --steps "$steps" \
    --eval-every "$eval_every" \
    --batch "$batch" \
    --block-size "$block_size" \
    --eval-batches "$eval_batches" \
    --test-stories "$test_stories" \
    --prior-order "$prior_order" \
    --prior-discount "$prior_discount" \
    --prior-smoothing "$prior_smoothing" \
    --device auto \
    --threads "$THREADS" \
    --report-dir "$OUT/reports" \
    2>&1 | tee "$OUT/logs/research.log"
}

run_matrix() {
  local variants="${VARIANTS:-gpt-sdpa gpt-2l gpt-3l \
fsm-la-chunk fsm-la-k1 gpt-hybrid-1-1 gpt-hybrid-1-3 fsm-r \
lru gla recursive-2x2 recursive-1x4 fractal vsa nca mdlm \
mor-2 mor-4 lowrank-r32 lowrank-r16 mod-c33 mod-c50 \
value-residual local-conv5 local-bigram local-hist3 local-both \
local-hist3-adam1e3 local-noattn local-lru-hist3 local-gla-hist3 nca-hist3 \
adam-1e3 muon-gpt muon-local-hist3 muon-local-noattn muon-nca muon-fsm-la}"
  local stories="${STORIES:-2000}"
  local steps="${STEPS:-2000}"
  local eval_every="${EVAL_EVERY:-250}"
  local batch="${BATCH:-16}"
  local block_size="${BLOCK_SIZE:-128}"
  local test_stories="${TEST_STORIES:-500}"
  local eval_batches="${EVAL_BATCHES:-20}"

  "$PYTHON" -m src.compare \
    --variants $variants \
    --seeds $SEEDS \
    --stories "$stories" \
    --steps "$steps" \
    --eval-every "$eval_every" \
    --batch "$batch" \
    --block-size "$block_size" \
    --eval-batches "$eval_batches" \
    --test-stories "$test_stories" \
    "${TOKENIZER_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    --target-bpc "$TARGET_BPC" \
    --device auto \
    --threads "$THREADS" \
    --checkpoint-dir "$OUT/checkpoints" \
    --report-dir "$OUT/reports" \
    --log-dir "$OUT/logs"

  local variant seed
  for variant in $variants; do
    for seed in $SEEDS; do
      run_probes "${variant}_s${seed}" "$seed" \
        || echo "warning: probes failed for ${variant}_s${seed}" >&2
    done
  done
}

run_smoke() {
  local seed name
  for seed in $SEEDS; do
    name="smoke_s${seed}"
    run_pipeline "$name" "$seed" \
      --arch fsm-la --fsm-scales 4 --fsm-decay-min 0.5 --fsm-decay-max 0.99 \
      --stories 100 --steps 10 --eval-every 5 --batch 4
    run_eval "$name" "$seed" 100 20
    run_bench "$name"
  done
  PYTHONPATH="$PWD" "$PYTHON" scripts/verify_research.py \
    2>&1 | tee "$OUT/logs/verify_research.log"
  PYTHONPATH="$PWD" "$PYTHON" scripts/smoke_models.py \
    2>&1 | tee "$OUT/logs/smoke_models.log"
  "$PYTHON" -m src.parity \
    --report-dir "$OUT/reports" \
    2>&1 | tee "$OUT/logs/parity.log"
}

case "$EXPERIMENT" in
  smoke)
    run_smoke
    ;;
  phase1)
    run_phase1
    ;;
  k_sweep)
    run_k_sweep
    ;;
  data)
    run_data
    ;;
  matrix)
    run_matrix
    ;;
  research)
    run_research
    ;;
  all)
    run_smoke
    run_phase1
    run_k_sweep
    run_data
    run_matrix
    run_research
    ;;
  *)
    echo "unknown EXPERIMENT: $EXPERIMENT" >&2
    exit 2
    ;;
esac

{
  echo "profile=$PROFILE"
  echo "experiment=$EXPERIMENT"
  echo "repo=$REPO_URL"
  echo "branch=$REPO_BRANCH"
  echo "commit=$(git rev-parse HEAD)"
  echo "started_utc=$STARTED_UTC"
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "seeds=$SEEDS"
  echo "threads=$THREADS"
  echo "variants=${VARIANTS:-}"
  echo "stories=${STORIES:-2000}"
  echo "steps=${STEPS:-2000}"
  echo "eval_every=${EVAL_EVERY:-250}"
  echo "batch=${BATCH:-16}"
  echo "block_size=${BLOCK_SIZE:-128}"
  echo "test_stories=${TEST_STORIES:-500}"
  echo "eval_batches=${EVAL_BATCHES:-20}"
  echo "tokenizer=$TOKENIZER"
  echo "bpe_vocab_size=$BPE_VOCAB_SIZE"
  echo "bpe_min_frequency=$BPE_MIN_FREQUENCY"
  echo "target_bpc=$TARGET_BPC"
  echo "data_unit=$DATA_UNIT"
  echo "bag_size=$BAG_SIZE"
  echo "bag_ratio=$BAG_RATIO"
  echo "bag_weight=$BAG_WEIGHT"
  echo "research_variants=$RESEARCH_VARIANTS"
  echo "prior_order=$PRIOR_ORDER"
  echo "prior_discount=$PRIOR_DISCOUNT"
  echo "prior_smoothing=$PRIOR_SMOOTHING"
} > "$OUT/manifest.txt"

echo "experiment complete: $EXPERIMENT"
