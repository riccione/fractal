#!/usr/bin/env bash
# Provision one EC2 instance, run the full comparison matrix, download results,
# and destroy the instance unless --keep is set.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TF_DIR="$ROOT/infra/terraform"
RUN_REMOTE="$ROOT/infra/run_remote.sh"

PROFILE=""
BRANCH="$(git -C "$ROOT" branch --show-current 2>/dev/null || true)"
BRANCH="${BRANCH:-main}"
VARIANTS="gpt-sdpa fsm-la-chunk gpt-hybrid-1-1 gpt-hybrid-1-3 fsm-r \
lru gla mdlm recursive mor lowrank mod local-hist3 muon-local-hist3 \
local-noattn muon-local-noattn fractal vsa nca"
SEEDS="1337 1338 1339"
THREADS=""
STORIES="2000"
STEPS="2000"
EVAL_EVERY="250"
BATCH="16"
BLOCK_SIZE="128"
TEST_STORIES="500"
EVAL_BATCHES="20"
TOKENIZER="char"
BPE_VOCAB_SIZE="16384"
BPE_MIN_FREQUENCY="1"
TARGET_BPC="0.0"
DATA_UNIT="tokens"
BAG_SIZE="4"
BAG_RATIO="0.3"
BAG_WEIGHT="uniform"
RESULTS_DIR=""
MAX_WAIT="21600"
POLL="30"
KEEP=0
DRY_RUN=0
REPO_URL=""
GIT_SSH_KEY=""

usage() {
  cat <<'EOF'
Usage: ./infra/run_matrix.sh --profile cpu|gpu [options]

Applies Terraform, runs `--experiment matrix` on the instance, downloads the
results into infra/results/, and destroys the instance unless --keep is set.

Options:
  --profile cpu|gpu       Required.
  --branch NAME           Git branch on the instance
                          (default: the current local branch).
  --variants "a b c"      Variants to compare.
  --seeds "1337 ..."      Seed list (default: 1337 1338 1339).
  --threads N             CPU threads (default: 8 on CPU, 4 on GPU).
  --stories N             Training stories (default: 2000).
  --steps N               Training steps (default: 2000).
  --eval-every N          Eval interval (default: 250).
  --batch N               Batch size (default: 16).
  --block-size N          Context length (default: 128).
  --test-stories N        Held-out test stories (default: 500).
  --eval-batches N        Eval batches per split (default: 20).
  --tokenizer char|unicode|bpe|byte  Tokenizer (default: char).
  --bpe-vocab-size N      BPE target vocabulary size (default: 16384).
  --bpe-min-frequency N   BPE minimum merge frequency (default: 1).
  --target-bpc VALUE      Stop at validation BPC <= VALUE (default: 0 = off).
  --data-unit tokens|bags Data unit (default: tokens).
  --bag-size N            Tokens per bag for TST (default: 4).
  --bag-ratio R           Superposition fraction (default: 0.3).
  --bag-weight NAME       uniform or power (default: uniform).
  --results-dir DIR       Local result root (default: infra/results).
  --repo-url URL          Git clone URL. Defaults to origin.
  --git-ssh-key PATH      SSH private key for a private SSH repo.
  --max-wait SECONDS      Maximum wait for the remote run (default: 21600).
  --poll SECONDS          Poll interval (default: 30).
  --keep                  Leave the instance running after the run.
  --dry-run               Print the commands without applying or running.
  -h|--help               Show this help.

Set GIT_TOKEN for a private HTTPS repo and CUDA_INDEX to override the GPU wheel
index. The script requires Terraform, AWS credentials, and the SSH key from
infra/keygen.sh.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --stories) STORIES="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --eval-every) EVAL_EVERY="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --block-size) BLOCK_SIZE="$2"; shift 2 ;;
    --test-stories) TEST_STORIES="$2"; shift 2 ;;
    --eval-batches) EVAL_BATCHES="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --bpe-vocab-size) BPE_VOCAB_SIZE="$2"; shift 2 ;;
    --bpe-min-frequency) BPE_MIN_FREQUENCY="$2"; shift 2 ;;
    --target-bpc) TARGET_BPC="$2"; shift 2 ;;
    --data-unit) DATA_UNIT="$2"; shift 2 ;;
    --bag-size) BAG_SIZE="$2"; shift 2 ;;
    --bag-ratio) BAG_RATIO="$2"; shift 2 ;;
    --bag-weight) BAG_WEIGHT="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --git-ssh-key) GIT_SSH_KEY="$2"; shift 2 ;;
    --max-wait) MAX_WAIT="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

case "$PROFILE" in
  cpu|gpu) ;;
  *) echo "--profile cpu|gpu is required" >&2; usage; exit 2 ;;
esac

case "$TOKENIZER" in
  char|unicode|bpe|byte) ;;
  *) echo "invalid --tokenizer: $TOKENIZER" >&2; exit 2 ;;
esac

case "$DATA_UNIT" in
  tokens|bags) ;;
  *) echo "invalid --data-unit: $DATA_UNIT" >&2; exit 2 ;;
esac

case "$BAG_WEIGHT" in
  uniform|power) ;;
  *) echo "invalid --bag-weight: $BAG_WEIGHT" >&2; exit 2 ;;
esac

if [ -z "$THREADS" ]; then
  if [ "$PROFILE" = "cpu" ]; then
    THREADS=8
  else
    THREADS=4
  fi
fi

if ! command -v terraform >/dev/null 2>&1; then
  echo "terraform is not installed" >&2
  exit 2
fi

if [ "$DRY_RUN" -eq 0 ]; then
  if [ ! -f "$ROOT/infra/keys/fractal_aws" ]; then
    echo "missing SSH key: $ROOT/infra/keys/fractal_aws" >&2
    echo "run: bash infra/keygen.sh" >&2
    exit 2
  fi
  if [ ! -f "$TF_DIR/${PROFILE}.tfvars" ]; then
    echo "missing Terraform vars: $TF_DIR/${PROFILE}.tfvars" >&2
    exit 2
  fi
fi

RUN_ARGS=(
  --profile "$PROFILE"
  --experiment matrix
  --branch "$BRANCH"
  --threads "$THREADS"
  --seeds "$SEEDS"
  --variants "$VARIANTS"
  --stories "$STORIES"
  --steps "$STEPS"
  --eval-every "$EVAL_EVERY"
  --batch "$BATCH"
  --block-size "$BLOCK_SIZE"
  --test-stories "$TEST_STORIES"
  --eval-batches "$EVAL_BATCHES"
  --tokenizer "$TOKENIZER"
  --bpe-vocab-size "$BPE_VOCAB_SIZE"
  --bpe-min-frequency "$BPE_MIN_FREQUENCY"
  --target-bpc "$TARGET_BPC"
  --data-unit "$DATA_UNIT"
  --bag-size "$BAG_SIZE"
  --bag-ratio "$BAG_RATIO"
  --bag-weight "$BAG_WEIGHT"
  --max-wait "$MAX_WAIT"
  --poll "$POLL"
)
if [ -n "$RESULTS_DIR" ]; then
  RUN_ARGS+=(--results-dir "$RESULTS_DIR")
fi
if [ -n "$REPO_URL" ]; then
  RUN_ARGS+=(--repo-url "$REPO_URL")
fi
if [ -n "$GIT_SSH_KEY" ]; then
  RUN_ARGS+=(--git-ssh-key "$GIT_SSH_KEY")
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "terraform -chdir=$TF_DIR init -input=false"
  echo "terraform -chdir=$TF_DIR apply -var-file=${PROFILE}.tfvars -auto-approve"
  printf '%q ' "$RUN_REMOTE" "${RUN_ARGS[@]}"
  echo
  if [ "$KEEP" -eq 0 ]; then
    echo "terraform -chdir=$TF_DIR destroy -var-file=${PROFILE}.tfvars -auto-approve"
  fi
  exit 0
fi

APPLIED=0
cleanup() {
  local code=$?
  trap - EXIT
  if [ "$APPLIED" -eq 1 ]; then
    if [ "$KEEP" -eq 1 ]; then
      echo
      echo "Leaving the instance running. Destroy it with:"
      echo "  cd $TF_DIR && terraform destroy -var-file=${PROFILE}.tfvars"
    else
      echo
      echo "Destroying infrastructure for profile $PROFILE..."
      if ! terraform -chdir="$TF_DIR" destroy \
        -var-file="${PROFILE}.tfvars" -auto-approve; then
        echo "warning: terraform destroy failed; check the instance manually" >&2
      fi
    fi
  else
    echo
    echo "Terraform apply did not complete; no automatic destroy was attempted." >&2
    echo "Check the state manually if resources were partially created." >&2
  fi
  exit "$code"
}
trap cleanup EXIT

echo "Applying Terraform for profile $PROFILE..."
terraform -chdir="$TF_DIR" init -input=false
terraform -chdir="$TF_DIR" apply \
  -var-file="${PROFILE}.tfvars" -auto-approve
APPLIED=1

echo
echo "Running matrix: $VARIANTS"
"$RUN_REMOTE" "${RUN_ARGS[@]}"

echo
echo "Matrix complete."
