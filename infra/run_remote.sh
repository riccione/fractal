#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TF_DIR="$ROOT/infra/terraform"
KEY="$ROOT/infra/keys/fractal_aws"
REMOTE_SCRIPT="$ROOT/infra/remote/run_experiment.sh"
RESULTS_ROOT="$ROOT/infra/results"

PROFILE=""
EXPERIMENT="all"
BRANCH="main"
REPO_URL=""
GIT_TOKEN="${GIT_TOKEN:-}"
GIT_SSH_KEY=""
CUDA_INDEX="${CUDA_INDEX:-}"
THREADS="0"
SEEDS="1337"
VARIANTS=""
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
RESEARCH_VARIANTS="all"
PRIOR_ORDER="4"
PRIOR_DISCOUNT="0.75"
PRIOR_SMOOTHING="0.1"
DESTROY=0
MAX_WAIT="${MAX_WAIT:-43200}"
POLL="${POLL:-20}"
NETRC_LOCAL=""

cleanup_local() {
  if [ -n "$NETRC_LOCAL" ]; then
    rm -f "$NETRC_LOCAL"
  fi
}
trap cleanup_local EXIT

usage() {
  cat <<'EOF'
Usage: ./infra/run_remote.sh --profile cpu|gpu [options]

Assumes Terraform has already created the instance. It does not apply
infrastructure; pass --destroy to tear it down after downloading results.

Options:
  --profile cpu|gpu       Required. Selects the result label.
  --experiment NAME       all | phase1 | k_sweep | data | matrix | research | smoke
                          (default: all)
  --branch NAME           Git branch on the instance (default: main)
  --repo-url URL          Git clone URL. Defaults to origin, converted to HTTPS.
  --git-token TOKEN       HTTPS token for a private repo. Or set GIT_TOKEN.
  --git-ssh-key PATH      SSH private key for a private SSH repo.
  --threads N             CPU threads passed to experiments (0 = auto).
  --seeds "1337 ..."      Seed list (default: 1337).
  --variants "a b c"      Matrix variants (default: the curated full set).
  --research-variants LIST Research-suite variants, or 'all' (default: all).
  --prior-order N         N-gram prior order for the research suite (default: 4).
  --prior-discount F      N-gram prior discount (default: 0.75).
  --prior-smoothing F     N-gram prior smoothing (default: 0.1).
  --stories N             Training stories for matrix/research (default: 2000).
  --steps N               Training steps for matrix/research (default: 2000).
  --eval-every N          Eval interval for matrix/research (default: 250).
  --batch N               Batch size for matrix/research (default: 16).
  --block-size N          Context length for matrix/research (default: 128).
  --test-stories N        Held-out test stories for matrix/research (default: 500).
  --eval-batches N        Eval batches per split for matrix/research (default: 20).
  --tokenizer char|unicode|bpe|byte  Tokenizer for training (default: char).
  --bpe-vocab-size N      BPE target vocabulary size (default: 16384).
  --bpe-min-frequency N   BPE minimum merge frequency (default: 1).
  --target-bpc VALUE      Stop at validation BPC <= VALUE (default: 0 = off).
  --data-unit tokens|bags Data unit (default: tokens).
  --bag-size N            Tokens per bag for TST (default: 4).
  --bag-ratio R           Superposition fraction (default: 0.3).
  --bag-weight NAME       uniform or power (default: uniform).
  --results-dir DIR       Local result root (default: infra/results).
  --max-wait SECONDS      Maximum wait for the remote run (default: 43200).
  --poll SECONDS          Poll interval (default: 20).
  --destroy               Run terraform destroy after downloading results.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --git-token) GIT_TOKEN="$2"; shift 2 ;;
    --git-ssh-key) GIT_SSH_KEY="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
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
    --research-variants) RESEARCH_VARIANTS="$2"; shift 2 ;;
    --prior-order) PRIOR_ORDER="$2"; shift 2 ;;
    --prior-discount) PRIOR_DISCOUNT="$2"; shift 2 ;;
    --prior-smoothing) PRIOR_SMOOTHING="$2"; shift 2 ;;
    --results-dir) RESULTS_ROOT="$2"; shift 2 ;;
    --max-wait) MAX_WAIT="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --destroy) DESTROY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

case "$PROFILE" in
  cpu|gpu) ;;
  *) echo "--profile cpu|gpu is required" >&2; usage; exit 2 ;;
esac

case "$EXPERIMENT" in
  all|phase1|k_sweep|data|matrix|research|smoke) ;;
  *) echo "invalid --experiment: $EXPERIMENT" >&2; exit 2 ;;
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

if [ ! -f "$KEY" ]; then
  echo "missing SSH key: $KEY" >&2
  echo "run: bash infra/keygen.sh" >&2
  exit 2
fi
chmod 600 "$KEY"

if ! command -v terraform >/dev/null 2>&1; then
  echo "terraform is not installed" >&2
  exit 2
fi

HOST="$(terraform -chdir="$TF_DIR" output -raw public_ip 2>/dev/null || true)"
SSH_USER="$(terraform -chdir="$TF_DIR" output -raw ssh_user 2>/dev/null || true)"
TF_GPU="$(terraform -chdir="$TF_DIR" output -raw gpu 2>/dev/null || true)"
TF_INSTANCE="$(terraform -chdir="$TF_DIR" output -raw instance_type 2>/dev/null || true)"

if [ -z "$HOST" ] || [ -z "$SSH_USER" ]; then
  echo "No running instance found in Terraform outputs. Create it first:" >&2
  echo "  cd infra/terraform && terraform init && terraform apply -var-file=${PROFILE}.tfvars" >&2
  exit 2
fi
if [ -z "$TF_GPU" ]; then
  TF_GPU=false
fi
if [ -z "$TF_INSTANCE" ]; then
  TF_INSTANCE=unknown
fi

if [ "$PROFILE" = "gpu" ] && [ "$TF_GPU" != "true" ]; then
  echo "profile is gpu but Terraform reports gpu=$TF_GPU" >&2
  exit 2
fi
if [ "$PROFILE" = "cpu" ] && [ "$TF_GPU" = "true" ]; then
  echo "profile is cpu but Terraform reports gpu=$TF_GPU" >&2
  exit 2
fi

if [ -z "$REPO_URL" ]; then
  REPO_URL="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
fi
if [ -z "$REPO_URL" ]; then
  echo "no git origin found; pass --repo-url" >&2
  exit 2
fi
if [ -z "$GIT_SSH_KEY" ]; then
  if [[ "$REPO_URL" =~ ^git@github\.com:(.+)$ ]]; then
    REPO_URL="https://github.com/${BASH_REMATCH[1]}"
  elif [[ "$REPO_URL" =~ ^ssh://git@github\.com/(.+)$ ]]; then
    REPO_URL="https://github.com/${BASH_REMATCH[1]}"
  fi
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)-${PROFILE}"
RESULT_DIR="$RESULTS_ROOT/$RUN_ID"
mkdir -p "$RESULT_DIR"
KNOWN_HOSTS="$RESULT_DIR/known_hosts"

SSH_OPTS=(
  -i "$KEY"
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o UserKnownHostsFile="$KNOWN_HOSTS"
  -o ConnectTimeout=10
  -o ServerAliveInterval=30
)
SCP_OPTS=(
  -i "$KEY"
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o UserKnownHostsFile="$KNOWN_HOSTS"
  -o ConnectTimeout=10
)

echo "instance: $TF_INSTANCE ($PROFILE) at $HOST"
echo "results:  $RESULT_DIR"

for _ in $(seq 1 120); do
  if ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" true 2>/dev/null; then
    break
  fi
  sleep 5
done

if ! ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" true 2>/dev/null; then
  echo "SSH did not become ready at $SSH_USER@$HOST" >&2
  echo "check the security group CIDR and the key from infra/keygen.sh" >&2
  exit 3
fi

ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
  "timeout 300 cloud-init status --wait >/dev/null 2>&1 || true"

ENV_FILE="$RESULT_DIR/remote.env"
NETRC_REMOTE=""
KEY_REMOTE=""
{
  printf 'REPO_URL=%q\n' "$REPO_URL"
  printf 'REPO_BRANCH=%q\n' "$BRANCH"
  printf 'EXPERIMENT=%q\n' "$EXPERIMENT"
  printf 'PROFILE=%q\n' "$PROFILE"
  printf 'THREADS=%q\n' "$THREADS"
  printf 'SEEDS=%q\n' "$SEEDS"
  printf 'VARIANTS=%q\n' "$VARIANTS"
  printf 'STORIES=%q\n' "$STORIES"
  printf 'STEPS=%q\n' "$STEPS"
  printf 'EVAL_EVERY=%q\n' "$EVAL_EVERY"
  printf 'BATCH=%q\n' "$BATCH"
  printf 'BLOCK_SIZE=%q\n' "$BLOCK_SIZE"
  printf 'TEST_STORIES=%q\n' "$TEST_STORIES"
  printf 'EVAL_BATCHES=%q\n' "$EVAL_BATCHES"
  printf 'TOKENIZER=%q\n' "$TOKENIZER"
  printf 'BPE_VOCAB_SIZE=%q\n' "$BPE_VOCAB_SIZE"
  printf 'BPE_MIN_FREQUENCY=%q\n' "$BPE_MIN_FREQUENCY"
  printf 'TARGET_BPC=%q\n' "$TARGET_BPC"
  printf 'DATA_UNIT=%q\n' "$DATA_UNIT"
  printf 'BAG_SIZE=%q\n' "$BAG_SIZE"
  printf 'BAG_RATIO=%q\n' "$BAG_RATIO"
  printf 'BAG_WEIGHT=%q\n' "$BAG_WEIGHT"
  printf 'RESEARCH_VARIANTS=%q\n' "$RESEARCH_VARIANTS"
  printf 'PRIOR_ORDER=%q\n' "$PRIOR_ORDER"
  printf 'PRIOR_DISCOUNT=%q\n' "$PRIOR_DISCOUNT"
  printf 'PRIOR_SMOOTHING=%q\n' "$PRIOR_SMOOTHING"
} > "$ENV_FILE"

if [ -n "$CUDA_INDEX" ]; then
  printf 'CUDA_INDEX=%q\n' "$CUDA_INDEX" >> "$ENV_FILE"
fi

if [ -n "$GIT_TOKEN" ]; then
  NETRC_LOCAL="$(mktemp "${TMPDIR:-/tmp}/fractal-netrc.XXXXXX")"
  NETRC_REMOTE="/tmp/fractal-run.netrc"
  GIT_HOST="$(printf '%s' "$REPO_URL" | sed -E 's#^https?://([^/]+)/.*#\1#')"
  {
    printf 'machine %s\n' "$GIT_HOST"
    printf 'login x-access-token\n'
    printf 'password %s\n' "$GIT_TOKEN"
  } > "$NETRC_LOCAL"
  chmod 600 "$NETRC_LOCAL"
  printf 'GIT_NETRC=%q\n' "$NETRC_REMOTE" >> "$ENV_FILE"
fi

if [ -n "$GIT_SSH_KEY" ]; then
  if [ ! -f "$GIT_SSH_KEY" ]; then
    echo "missing --git-ssh-key file: $GIT_SSH_KEY" >&2
    exit 2
  fi
  KEY_REMOTE="/tmp/fractal-run.gitkey"
  printf 'GIT_SSH_KEY=%q\n' "$KEY_REMOTE" >> "$ENV_FILE"
fi

scp "${SCP_OPTS[@]}" "$REMOTE_SCRIPT" "$SSH_USER@$HOST:/tmp/fractal-run.sh"
scp "${SCP_OPTS[@]}" "$ENV_FILE" "$SSH_USER@$HOST:/tmp/fractal-run.env"
if [ -n "$GIT_TOKEN" ]; then
  scp "${SCP_OPTS[@]}" "$NETRC_LOCAL" "$SSH_USER@$HOST:/tmp/fractal-run.netrc"
  rm -f "$NETRC_LOCAL"
fi
if [ -n "$GIT_SSH_KEY" ]; then
  scp "${SCP_OPTS[@]}" "$GIT_SSH_KEY" "$SSH_USER@$HOST:/tmp/fractal-run.gitkey"
fi

ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
  "chmod 600 /tmp/fractal-run.netrc /tmp/fractal-run.gitkey 2>/dev/null || true; chmod +x /tmp/fractal-run.sh"

ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
  "nohup bash -c 'set -a; . /tmp/fractal-run.env; set +a; bash /tmp/fractal-run.sh' >/tmp/fractal-run.log 2>&1 & echo \$! >/tmp/fractal-run.pid"

START_TS=$(date +%s)
TIMED_OUT=0
while true; do
  if ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" 'test -f /tmp/fractal-run/done' 2>/dev/null; then
    break
  fi
  if ! ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
    'ps -p "$(cat /tmp/fractal-run.pid 2>/dev/null)" >/dev/null 2>&1' 2>/dev/null; then
    break
  fi
  NOW=$(date +%s)
  if [ $((NOW - START_TS)) -ge "$MAX_WAIT" ]; then
    TIMED_OUT=1
    break
  fi
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" "tail -n 4 /tmp/fractal-run.log" 2>/dev/null || true
  sleep "$POLL"
done

if [ "$TIMED_OUT" -eq 1 ]; then
  echo "timed out after ${MAX_WAIT}s; collecting whatever exists" >&2
fi

REMOTE_STATUS="$(ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" 'cat /tmp/fractal-run/status 2>/dev/null || echo 1' 2>/dev/null || echo 1)"
REMOTE_STATUS="${REMOTE_STATUS//[^0-9]/}"
REMOTE_STATUS="${REMOTE_STATUS:-1}"

if ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" 'test -d /tmp/fractal-run/out' 2>/dev/null; then
  if ! ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
    'tar -C /tmp/fractal-run -czf - out run.log status' \
    > "$RESULT_DIR/results.tar.gz" 2>/dev/null; then
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" \
      'tar -C /tmp/fractal-run -czf - out run.log' \
      > "$RESULT_DIR/results.tar.gz" || true
  fi
  if [ -s "$RESULT_DIR/results.tar.gz" ]; then
    tar -xzf "$RESULT_DIR/results.tar.gz" -C "$RESULT_DIR"
  fi
fi

if [ ! -f "$RESULT_DIR/run.log" ]; then
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" 'cat /tmp/fractal-run.log' \
    > "$RESULT_DIR/run.log" 2>/dev/null || true
fi

terraform -chdir="$TF_DIR" output -json > "$RESULT_DIR/terraform-output.json"

echo
echo "remote status: $REMOTE_STATUS"
echo "results:       $RESULT_DIR"
if [ "$TIMED_OUT" -eq 1 ]; then
  echo "the remote run may still be running; check $RESULT_DIR/run.log" >&2
fi
echo
if [ "$DESTROY" -eq 1 ]; then
  echo "Destroying infrastructure for profile $PROFILE..."
  if terraform -chdir="$TF_DIR" destroy \
    -var-file="${PROFILE}.tfvars" -auto-approve; then
    echo "Infrastructure destroyed."
  else
    echo "warning: terraform destroy failed; check the instance manually" >&2
    exit 4
  fi
else
  echo "Instance is still running. Destroy it when you are done:"
  echo "  cd infra/terraform && terraform destroy -var-file=${PROFILE}.tfvars"
  echo "Or re-run with --destroy next time."
fi

exit "$REMOTE_STATUS"
