# fractal

A minimal GPT pipeline for a small slice of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), with
character-level or byte-level BPE tokenization and automatic CPU/CUDA/MPS device
selection. This is a verification harness: the goal is to prove that data
loading, tokenization, training, checkpointing, and sampling work end to end. It
is not tuned for model quality.

## Hardware target

- Default laptop target: ThinkPad T480, Intel i5-8350U, 4 physical cores / 8
  threads, no GPU.
- `--device auto` prefers CUDA, then MPS, then CPU.
- FP32 by default on every backend. GPT attention uses SDPA by default; a
  manual-mask reference remains available. No `torch.compile` or mixed
  precision yet.
- CPU threads are auto-selected; override with `--threads`.

The measured forward+backward rate for the default model on the laptop is about
**25-35k tok/s** (batch 16 x 128 tokens), well above the 300 tok/s gate.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (pinned in
`.python-version`).

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`pyproject.toml` points torch at the PyTorch CPU index, so `uv sync` installs
the `+cpu` wheel instead of the default wheel with unused CUDA libraries. The
second command should print a `+cpu` version and `False`.

## GPU / CUDA

The default project environment stays CPU-only. For a CUDA machine, create a
separate GPU environment so the CPU install is untouched:

```bash
bash scripts/setup_cuda.sh
```

This creates `.venv-gpu/` and installs the CUDA wheel (`cu124` by default). If
your driver needs a different CUDA build, override it:

```bash
CUDA_INDEX=https://download.pytorch.org/whl/cu121 bash scripts/setup_cuda.sh
```

Verify and run from the repository root:

```bash
.venv-gpu/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

.venv-gpu/bin/python -m src.pipeline \
  --arch fsm-la --stories 2000 --steps 2000 --eval-every 250 \
  --batch 16 --device auto --out checkpoints/fsm_la_gpu.pt

.venv-gpu/bin/python -m src.compare \
  --variants gpt fsm-la fsm-r --seeds 1337 --device auto
```

`--device auto` selects `cuda:0` when the CUDA wheel and driver are present.
Checkpoints are saved as CPU tensors, so they load on either backend.
`--threads` still controls CPU-side work; it has no effect on GPU kernels.

On a g4dn.xlarge (T4, 4 vCPU), the GPU has plenty of memory for this model, but
the small host may bottleneck data/eval work. A many-core CPU instance can be
competitive for a 0.2M-parameter model.

For Terraform-based CPU/GPU EC2 provisioning and automatic result download, see
[`infra/README.md`](infra/README.md). Before provisioning, you need AWS API
credentials through the standard AWS credential chain (no AWS key is stored in
this repo) plus an SSH key generated locally with `bash infra/keygen.sh`; see
[`infra/README.md#aws-credentials-and-keys`](infra/README.md#aws-credentials-and-keys)
for the exact requirements, IAM actions, quotas, and state-file notes.

## Data

The pipeline sends a single HTTP range request for the first **3 MiB** of
`TinyStories-train.txt` and caches it at `data/tinystories_slice.txt`. It never
downloads the full 1.9 GB corpus. Stories are split on the dataset's
`<|endoftext|>` separator; the incomplete story at the byte-range boundary is
discarded.

The 2000-story slice used by the real run is about 3.14M cached characters,
split 90/10 by story into 1.53M train characters and 165k validation characters.
Delete `data/` to force a refetch.

## Tokenizer and data unit

Three tokenizers and two data units are available:

- `--tokenizer char` or `--tokenizer unicode` (default): the historical
  character-level tokenizer. It builds a sorted `char -> int` mapping from the
  selected stories. Every token is one Unicode code point; the 2,000-story slice
  gives a 79-token vocab.
- `--tokenizer bpe`: a byte-level BPE tokenizer trained on the **training
  stories only** with Hugging Face `tokenizers`. Use
  `--bpe-vocab-size 8192`, `16384`, or `32768`. The requested size is a target:
  on the 1.5M-character training split, `min_frequency=1` reaches 8,192 and
  saturates at about **9.4k** actual tokens (about 4.2x fewer tokens than
  characters). Requesting 16k or 32k therefore produces the same ~9.4k vocab
  here; use a larger data slice if you need a genuinely larger vocabulary.
  Byte-level BPE can encode any UTF-8 text, so test stories no longer need the
  character-vocab filter.
- `--tokenizer byte`: one token per UTF-8 byte, no learned vocabulary. Use
  `--arch byte-patch` for the fixed-patch BLT-lite model.

`--data-unit tokens` (default) is ordinary next-token prediction.
`--data-unit bags` trains on bags of contiguous base tokens with Token
Superposition Training, then recovers with standard next-token training.
`--arch byte-patch` is a separate fixed-patch byte model, not a bag variant.

```bash
# Char baseline
uv run python -m src.pipeline --tokenizer char \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/char_gpt.pt

# BPE, 16k vocab
uv run python -m src.pipeline --tokenizer bpe --bpe-vocab-size 16384 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/bpe16k_gpt.pt
```

The checkpoint stores the tokenizer state, so evaluation and benchmarking use
the exact mapping that was trained:

```bash
uv run python -m src.evaluate --checkpoint checkpoints/bpe16k_gpt.pt --test-stories 500
```

BPE reduces the number of training tokens per character by roughly 4x on this
corpus, but token-level loss is no longer comparable to character-level loss.
`--block-size` is still measured in tokens, so a 128-token window covers more
characters under BPE. Evaluation reports **bits per character**:

```text
bits_per_char = bits_per_token * tokens_per_char
```

The training log prints `val_bpc` every evaluation. `--target-bpc` stops a run
after the first evaluation whose validation BPC is at or below the target:

```bash
uv run python -m src.pipeline --tokenizer bpe --bpe-vocab-size 16384 \
  --stories 2000 --steps 4000 --eval-every 250 --batch 16 \
  --target-bpc 1.8 --out checkpoints/bpe16k_target.pt
```

`src.compare` accepts the same options and records the step, wall-clock time,
and token count at which each seed reaches the target:

```bash
uv run python -m src.compare \
  --tokenizer bpe --bpe-vocab-size 16384 \
  --target-bpc 1.8 \
  --variants gpt-sdpa fsm-la-chunk lru \
  --seeds 1337 1338 1339
```

### Byte-patch BLT-lite

`--arch byte-patch` is a small fixed-patch byte model inspired by BLT. It is a
compression probe, not a full BLT:

- input is raw UTF-8 bytes (`--tokenizer byte`);
- `--patch-size T` groups bytes into non-overlapping patches;
- the patch embedding is the mean of its byte embeddings;
- a global transformer runs over patch positions;
- a parallel byte head predicts the next patch's bytes;
- loss and evaluation are in **bits per byte**.

```bash
uv run python -m src.pipeline \
  --arch byte-patch --tokenizer byte \
  --block-size 512 --patch-size 4 \
  --stories 260 --steps 200 --eval-every 50 --batch 8 \
  --out checkpoints/byte_patch_t4.pt
```

`--block-size` is measured in bytes for this model and must be divisible by
`--patch-size`. Entropy-based dynamic patching and the local encoder/decoder
cross-attention are not implemented yet; see
[`docs/byte-latent-transformer-plan.md`](docs/byte-latent-transformer-plan.md).

### Bags and Token Superposition Training

`--data-unit bags` implements the two-phase TST recipe from Nous Research:

1. **Superposition phase.** Split the base tokens into non-overlapping bags of
   `--bag-size` tokens. Each input position is the mean of its bag's token
   embeddings; the target is the next bag. The multi-hot objective is evaluated
   as the mean cross-entropy over the tokens in the target bag.
2. **Recovery phase.** Train normally on next-token prediction for the remaining
   steps. The final checkpoint is a standard next-token model.

```bash
# Unicode bags: 30% of steps in superposition, bag size 4
uv run python -m src.pipeline --tokenizer unicode \
  --data-unit bags --bag-size 4 --bag-ratio 0.3 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/unicode_bags.pt

# BPE bags
uv run python -m src.pipeline --tokenizer bpe --bpe-vocab-size 8192 \
  --data-unit bags --bag-size 4 --bag-ratio 0.3 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/bpe_bags.pt
```

Bagging is supported for `gpt`, `fsm-la`, `gpt-hybrid`, `lru`, `gla`,
`recursive`, `fractal`, and `nca`. It is rejected for `fsm-r`, `vsa`, and
`mdlm`, which are not plain autoregressive token-embedding models.
`--bag-weight uniform` is the default; `--bag-weight power` uses the paper's
`1/i` weighting inside each target bag. A `--bag-ratio` of `1.0` leaves no
recovery phase, so the checkpoint is not a usable next-token model.

During the bag phase the log prints `bag_train` and `bag_val` MCE losses.
Token-level `val_bpc` is only a diagnostic until recovery; `--target-bpc` is
checked only after the recovery phase starts. `compare.py` records the target
step, wall-clock time, and text tokens consumed. For bag runs, the `train tok/s`
column remains a standard token-mode benchmark of the recovered model; the
target time is the actual two-phase training time.

```bash
uv run python -m src.compare \
  --tokenizer unicode --data-unit bags --bag-size 4 --bag-ratio 0.3 \
  --target-bpc 1.8 \
  --variants gpt-sdpa fsm-la-chunk lru \
  --seeds 1337 1338 1339
```

TST is unproven at 0.2M scale. The design notes, implementation phases, and
risk list are in [`docs/token-superposition-plan.md`](docs/token-superposition-plan.md).

Byte-level patch models and compute-optimal tokenization are investigated in
[`docs/byte-latent-transformer-plan.md`](docs/byte-latent-transformer-plan.md).
The short version is that tokenization is a compute hyperparameter, but this
repo is data-limited at 1.5M bytes, so a fixed-patch BLT-lite compression sweep
is the sensible first experiment rather than a full BLT implementation.

### Mixture-of-Recursions

`--arch mor` reuses a shared block stack and routes each token to a different
recursion depth. The first pass keeps all tokens; deeper passes keep a
capacity-controlled top-k subset. Tokens that exit keep their current hidden
state.

```bash
uv run python -m src.pipeline \
  --arch mor --n-layer 2 --mor-recursions 2 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/mor_2.pt
```

This is a MoR-lite: expert-choice routing, per-sequence top-k compaction,
recursion-wise attention, and gated residual updates. It does not yet implement
token-choice routing, persistent KV caches, or depth-wise inference batching.
The design and experiment plan are in
[`docs/mixture-of-recursions-plan.md`](docs/mixture-of-recursions-plan.md).

### Low-rank weights

`--arch lowrank` replaces every non-embedding matrix in the transformer with a
rank-`r` factorization, `W = U V`. Embeddings and the tied output head stay
dense. This is the smallest and most conventional efficiency probe in the repo:

```bash
uv run python -m src.pipeline \
  --arch lowrank --lowrank-rank 16 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/lowrank_r16.pt
```

The implementation is a naive factorization. It does **not** include Spectron's
spectral renormalization or orthogonalization; it can be paired with
`--optimizer muon`, but that is not the full Spectron recipe. It is a
parameter/quality screen rather than a reproduction of the 2026 low-rank
pretraining results. See
[`docs/efficiency-probes.md`](docs/efficiency-probes.md).

### Mixture-of-Depths

`--arch mod` adds a per-layer router that sends only a fixed fraction of tokens
through each transformer block. Tokens that are not selected skip the block
through the residual path. The first layer stays dense by default; later layers
use `--mod-capacity`:

```bash
uv run python -m src.pipeline \
  --arch mod --n-layer 4 --mod-capacity 0.5 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/mod_c50.pt
```

This is a MoD-lite: expert-choice per-sequence top-k, compacted attention among
selected tokens, and gated residual updates. It does not implement the paper's
predictor-based sampling path, routed-token KV caches, or depth-wise inference
batching. The four-idea assessment is in
[`docs/efficiency-probes.md`](docs/efficiency-probes.md).

### Local context features and Muon

`--arch local` adds cheap local features to the transformer. The default mode
adds learned embeddings of the previous `--local-history` tokens to the input:

```bash
uv run python -m src.pipeline \
  --arch local --local-mode bigram --local-history 3 \
  --optimizer muon --muon-lr 0.01 --muon-nesterov --learning-rate 1e-3 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/local_hist3_muon.pt
```

`--local-mode conv --local-conv-kernel 5` adds a gated causal depthwise conv
branch, `--local-mode both` uses both, and `--local-bigram-bias` adds a learned
previous-token logit bias. `--local-no-attention` removes attention from the
local blocks, leaving an attention-free local MLP. `--arch local-ssm` combines
LRU/GLA recurrence with the same local history embeddings. `--optimizer muon`
applies Newton-Schulz orthogonalized momentum to hidden 2D matrices while
keeping embeddings, the output head, and 1D parameters on AdamW.
`--muon-nesterov`, `--muon-lr`, and `--muon-ns-steps` control it. `--arch nca`
also accepts `--nca-history` for previous-token embeddings.

In the 260-story/150-step three-seed screen, GPT with AdamW 3e-4 scored
3.837 test BPC; AdamW 1e-3 scored 3.488; `local-hist3` with AdamW 1e-3 scored
2.976; `local-hist3` with Muon-Nesterov scored 2.565; and adding training-time
n-gram soft-target distillation in the research harness reached 2.456. The
final distilled model is standalone at inference.

The non-transformer follow-up went further: an attention-free local MLP
(`--arch local --local-no-attention --local-history 3`, 159k params) with Muon
and distillation reached **2.418** and trained roughly twice as fast as the
transformer, while NCA with only 50k params reached 2.779. Full methods,
negatives, and caveats are in
[`docs/cheaper-smarter-research.md`](docs/cheaper-smarter-research.md) and
[`docs/non-transformer-research.md`](docs/non-transformer-research.md).

## Model

A small decoder-only transformer:

- pre-layer-norm blocks with learned token and position embeddings
- causal attention with SDPA by default; `--gpt-attn manual` keeps the explicit
  mask reference
- 4x GELU MLP
- weight-tied output head
- 4 layers, 4 heads, 64-dim, context window 128, dropout 0

With the default 79-character vocab from the 2000-story slice this is
**0.213M parameters**. With BPE the embedding and output head scale with the
BPE vocab size, so parameter counts are not comparable across tokenizers without
reading the reported value. The architecture is overridable with `--n-layer`,
`--n-head`, `--n-embd`, and `--block-size`.

### Parameter-count note

The original brief asked for both *4 layers / 4 heads / 64-dim embeddings* and
*~10M parameters*. Those are arithmetically incompatible: the stated dimensions
give ~0.21M. Reaching ~10M with 4 layers and 4 heads requires `d_model ≈ 448`.
This implementation keeps the literal dimensions and the 20-minute CPU budget.

This matters for the training gate, not just naming: a ~10M model is roughly
50x slower here, so 2000 steps at batch 1 would see only ~0.26M tokens (about
0.17 epoch), which cannot reach the required train/val losses. Scaling up should
therefore be a separate experiment with a longer token budget.

## Training

Smoke run (100 stories, 50 steps, eval every 25). This should finish in seconds:

```bash
uv run python -m src.pipeline \
  --stories 100 --steps 50 --eval-every 25 --batch 8 \
  --out checkpoints/smoke.pt
```

Real verification run (2000 stories, 2000 steps, eval every 250), with stdout
saved to a log:

```bash
mkdir -p logs
uv run python -m src.pipeline \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/model.pt 2>&1 | tee logs/real.log
```

The loop uses AdamW at `3e-4`, weight decay `0.01`, gradient clipping at `1.0`,
and evaluates the same fixed train and validation batches every 250 steps. It
prints step, train/val loss, validation perplexity, and wall clock. A checkpoint
is written at every evaluation, including the final step.

After training, the script samples 200 characters from `Once upon a time` at
temperature `0.8` and prints it. That sample is the end-to-end proof that the
tokenizer, model, and decoder agree.

See all options with:

```bash
uv run python -m src.pipeline --help
```

## Evaluating a checkpoint

`src/evaluate.py` loads the weights, config, and tokenizer from a checkpoint,
recomputes train/val loss on the original split, and optionally evaluates an
unseen test split from the rest of the cached slice:

```bash
uv run python -m src.evaluate \
  --checkpoint checkpoints/model.pt \
  --test-stories 500
```

It prints loss, token-level perplexity, and bits-per-character for each split,
generates three samples, and writes `reports/eval_YYYYmmdd-HHMMSS.json`. With the
default 2000-story split, batch 16, 20 eval batches, and seed 1337, the train/val
numbers should match the logged final metrics exactly; the report includes the
delta.

The test split uses stories after the first 2000 that contain only characters
in the checkpoint vocab. Stories with unseen characters are skipped because a
character-level model cannot encode them. The report records how many test
stories were requested, available, and used.

## Trying inference

Fast sample-only mode (no data fetch or loss evaluation):

```bash
uv run python -m src.evaluate \
  --checkpoint checkpoints/model.pt \
  --sample-only \
  --prompt "Once upon a time" \
  --gen-tokens 200 \
  --temperature 0.8 \
  --samples 3
```

Or benchmark sequential decoding:

```bash
uv run python -m src.bench \
  --checkpoint checkpoints/model.pt \
  --mode generate \
  --prompt "Once upon a time" \
  --gen-tokens 100 \
  --temperature 0.8
```

On the T480, sequential decode runs at roughly 300-400 tok/s (about 2.5-3.2
ms/token). This is much slower than batched training throughput because
generation is one forward pass per character.

## Throughput benchmark

The benchmark has three modes:

- `train`: forward+backward on random batches (the original throughput gate).
- `inference`: forward-only on random batches.
- `generate`: sequential decoding from a prompt, including the sample.

```bash
# Architecture-only run with random weights.
uv run python -m src.bench --mode train

# Load the trained checkpoint (config, weights, and tokenizer).
uv run python -m src.bench --checkpoint checkpoints/model.pt --mode train
uv run python -m src.bench --checkpoint checkpoints/model.pt --mode inference --batch 16
uv run python -m src.bench --checkpoint checkpoints/model.pt --mode generate --gen-tokens 100
```

`--checkpoint` ignores the architecture flags and uses the checkpoint config.
Train and inference modes warm up for 5 steps and time 20 steps by default;
generate mode warms up with 3 x 8 tokens and times `--gen-tokens` decodes.

Each run writes `reports/bench_YYYYmmdd-HHMMSS.json` with the mode, config,
parameter count, thread count, torch version, host, git commit, checkpoint,
timings, and the generated sample in generate mode. Reports are tracked in git
so runs can be compared later.

```bash
for f in reports/bench_*.json; do
  jq -r '"\(.timestamp)  \(.mode // "train")  \(.tok_per_s) tok/s  \(.git_commit)"' "$f"
done
```

Useful options: `--batch`, `--iters`, `--warmup`, `--gen-tokens`,
`--temperature`, `--prompt`, and `--report-dir`.

## Fractal Synaptic Matrix experiment

The term "Fractal Synaptic Matrix" comes from a single 2025 Zenodo paper
(FSM-HPR). It has no equations, code, or experimental results, and its abstract
describes the headline training numbers as hypothetical. This repository
therefore implements two **explicit, testable surrogates**, not a reproduction
of that paper.

### `fsm-la` — multi-scale synaptic attention

A GPT-compatible stack with softmax attention replaced by a causal,
multi-scale synaptic memory:

```text
q_t, k_t, v_t = W_q x_t, W_k x_t, W_v x_t
S_t^k = γ_k S_{t-1}^k + k_t v_t^T
z_t^k = γ_k z_{t-1}^k + k_t
o_t   = Σ_k α_k (q_t S_t^k) / (q_t z_t^k + ε)
```

`q`/`k` use non-negative `ELU+1` features and `q_t` is scaled by
`1/sqrt(head_dim)`. The state orientation is `k v^T`, so `q_t S_t` computes
`Σ_i (q_t·k_i) v_i`, matching the quadratic `(q k^T) v` implementation.

- `q/k/v` projections are shared across scales.
- Four log-spaced decays (`0.50, 0.80, 0.95, 0.99`) with learned gates.
- Same 4 layers, 4 heads, 64-dim embeddings, 4× MLP, and tied head as GPT.
- ~0.213M parameters, so this is a parameter-matched architecture comparison.
- `--fsm-no-pos-emb` removes learned position embeddings for the
  "no positional encodings" ablation.

### `fsm-r` — fixed holographic reservoir

- Fixed random complex phasors for characters and positions.
- Four decay scales, 8 complex features per scale (64 real features).
- Only a linear readout is trained: **5,135 parameters**.
- No backprop through the core; this tests the paper's ~5k-synapse claim.
- Expected to be much weaker than GPT; a negative result is a valid result.

### Running the comparison

```bash
# One seed, all three variants.
uv run python -m src.compare --variants gpt fsm-la fsm-r --seeds 1337

# Three seeds for a mean ± std comparison.
uv run python -m src.compare --variants gpt fsm-la fsm-r --seeds 1337 1338 1339

# Optional multi-scale ablation.
uv run python -m src.compare --variants fsm-la-k1 --seeds 1337
```

The runner uses the same 2,000-story slice, char tokenizer, 90/10 split,
context 128, batch 16, 2,000 steps, AdamW 3e-4, and 500 unseen in-vocab test
stories for every variant. It writes `reports/compare_*.json` and
`reports/compare_*.md`, plus per-run eval and benchmark reports.

Single runs are also available:

```bash
uv run python -m src.pipeline --arch fsm-la \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/fsm_la.pt

uv run python -m src.evaluate --checkpoint checkpoints/fsm_la.pt --test-stories 500
uv run python -m src.bench --arch fsm-la --mode train
```

The comparison reports test bits-per-character (primary), train/val/test loss,
perplexity, parameter count, checkpoint size, training and inference
throughput, and samples. Do not tune a variant to force a win; report the gap.

### Results (2000 steps, three seeds)

Lower test BPC is better. Values are mean ± population std.

| variant | params | test BPC | test PPL | train tok/s | inference tok/s | decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt` | 0.213M | 2.657 ± 0.027 | 6.31 | 32,033 ± 4,366 | 69,032 ± 8,069 | 354.9 ± 14.5 |
| `fsm-la` | 0.213M | **2.126 ± 0.012** | **4.36** | 15,373 ± 1,560 | 56,219 ± 6,690 | 195.0 ± 20.6 |
| `fsm-la-k1` (1 seed) | 0.213M | 2.736 | 6.66 | 33,291 | 71,516 | 278.7 |
| `fsm-r` | 0.005M | 5.219 ± 0.022 | 37.25 | 656,558 ± 142,328 | 1,483,169 ± 226,868 | 1,931.2 ± 19.6 |

The matched-parameter FSM-LA lowers test BPC by about 20% relative to GPT
(2.126 vs 2.657), with a small train/val gap. It costs roughly 2.1x training
throughput and 1.8x sequential decode speed because it evaluates four decay
scales. The single-scale ablation lands at 2.736 BPC, so the multi-scale memory,
not just the linear-attention mixer, is doing the work.

The 5k-parameter FSM-R reservoir is much faster but far weaker; it is a
paper-scale efficiency check, not a competitive language model. All of these
are 0.2M-scale experiments on a 1.5M-character training split, not evidence for
the source paper's LLaMA-relative claims.

## Exact paths and hybrid stack

The reference implementations remain available, but the fast paths are now
defaults:

- GPT attention uses `F.scaled_dot_product_attention` (`--gpt-attn sdpa`).
  `--gpt-attn manual` keeps the explicit-mask reference.
- FSM attention uses the chunkwise recurrent form (`--fsm-attn chunkwise`,
  `--fsm-chunk-size 64`). `--fsm-attn quadratic` keeps the full-matrix
  reference.
- GPT and FSM generation use KV/state caches, falling back to full forward when
  the learned absolute position window would slide.
- The FSM-R reservoir uses a chunked linear scan (`feature_impl="scan"`) instead
  of the full decay-matrix multiply.

`gpt-hybrid` interleaves GPT and FSM layers using a `gpt:fsm` ratio. The ratio
repeats until `--n-layer` is filled, so with the default four layers:

- `--hybrid-pattern 1:1` gives `gpt, fsm, gpt, fsm`.
- `--hybrid-pattern 1:3` gives `gpt, fsm, fsm, fsm`.

The non-attention parts are identical across layers, so the hybrids are
parameter-matched with GPT and FSM-LA at the same width and depth. Example
matrix:

```bash
uv run python -m src.compare \
  --variants gpt-sdpa fsm-la-chunk gpt-hybrid-1-1 gpt-hybrid-1-3 \
  --seeds 1337 1338 1339 \
  --stories 2000 --steps 2000 --eval-every 250 \
  --batch 16 --block-size 128 --test-stories 500
```

For a token-matched long-context check, scale steps inversely with context:
`--block-size 512 --steps 500` and `--block-size 1024 --steps 250`. Learned
absolute position embeddings are trained at the target window; RoPE/ALiBi would
be the next step only if generation beyond the trained window matters. The
sequential local matrix is in `scripts/run_long_context.sh`. Design notes are in
[`docs/attention-speed-plan.md`](docs/attention-speed-plan.md).

### Long-context results

Both runs use the same 4.096M-token budget as 2,000 steps at context 128:
500 steps at 512 (3 seeds) and 250 steps at 1024 (1 seed). They therefore
measure context scaling at a fixed token budget, not a fixed number of
optimizer steps.

| variant | 512 BPC | 512 train tok/s | 512 decode tok/s | 1024 BPC | 1024 train tok/s | 1024 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fsm-la-chunk` | **2.707 ± 0.010** | 7,791 | 231.0 | **3.161** | 7,631 | 223.6 |
| `gpt-hybrid-1-3` | 2.750 ± 0.012 | 9,985 | 254.1 | 3.198 | 5,953 | 259.1 |
| `gpt-hybrid-1-1` | 2.774 ± 0.014 | 10,524 | 314.1 | 3.176 | 7,050 | 302.2 |
| `gpt-sdpa` | 3.362 ± 0.008 | 22,103 | 449.8 | 3.507 | 16,583 | 532.8 |

FSM-LA remains the BPC winner at every context. Hybrid 1:3 stays within
0.044 BPC of it at 512 and 0.037 at 1024, so the recommended hybrid remains
inside the 0.05-BPC margin. GPT-SDPA is always the fastest and always the
weakest; the relative hybrid/FSM gap narrows at longer contexts.

## Parity harness

`src/parity.py` compares the reference implementations against faster or more
standard alternatives on a tiny offline dataset:

- GPT manual causal attention vs `F.scaled_dot_product_attention` logits.
- FSM quadratic attention vs chunkwise attention at several chunk sizes.
- FSM-R full decay-matrix features vs the chunked linear scan.
- GPT KV-cached incremental decode vs full-forward decode.
- FSM recurrent-state cached decode vs full-forward decode.
- Hybrid cached decode vs full-forward decode.

The default run uses a short built-in passage with 2 layers, 2 heads, 16-dim
embeddings, batch 2, and sequence 32. It finishes in well under a second on CPU
and needs no data download:

```bash
uv run python -m src.parity
```

To use a few stories from a cached TinyStories slice instead:

```bash
uv run python -m src.parity --data data/tinystories_slice.txt --stories 4 --seq-len 32
```

The script prints one PASS/FAIL line per check, writes
`reports/parity_*.json` and `reports/parity_*.md`, and exits nonzero if any
check fails. `--checks`, `--chunk-sizes`, `--dtype float64` (tighter tolerances,
slower), `--atol`, `--rtol`, and `--no-report` are available. The pass condition
is `torch.allclose` at the reported tolerances; argmax agreement is shown as an
additional signal, and max relative error is informational because logits near
zero can inflate it.

## Radical experiments

The agenda in [`docs/radical-experiments.md`](docs/radical-experiments.md) goes
beyond attention: pure recurrent models, masked diffusion, recursive depth, a
multi-scale fractal hierarchy, a VSA memory, a causal cellular automaton, a
non-neural n-gram baseline, and capability probes. These are
implementation-first experiments; no training results are claimed yet.

| arch | module | idea |
| --- | --- | --- |
| `lru` | `src/ssm.py` | real diagonal linear recurrent unit, chunkwise scan, recurrent decode |
| `gla` | `src/ssm.py` | input-gated linear attention, chunkwise scan, recurrent decode |
| `recursive` | `src/recursive.py` | weight-shared transformer depth with optional deep supervision |
| `mor` | `src/mor.py` | shared transformer stack with expert-choice adaptive recursion depth |
| `lowrank` | `src/lowrank.py` | GPT with low-rank attention and MLP matrices |
| `mod` | `src/mod.py` | per-layer top-k token routing (Mixture-of-Depths) |
| `local` | `src/local_gpt.py` | GPT with learned previous-token embeddings or causal conv branches |
| `local-ssm` | `src/local_ssm.py` | LRU/GLA recurrence with local history embeddings |
| `value-residual` | `src/value_residual.py` | first-layer value residual or shared-value attention |
| `byte-patch` | `src/patch_model.py` | fixed-patch byte-level BLT-lite compression probe |
| `fractal` | `src/fractal.py` | two-level causal hierarchy with a shared transformer block |
| `vsa` | `src/vsa.py` | fixed multi-scale complex phasor memory with a trained readout |
| `nca` | `src/nca.py` | causal, weight-shared 1D cellular automaton |
| `mdlm` | `src/diffusion.py` | masked discrete diffusion with iterative unmasking |

The non-neural control and the probes are separate tools:

```bash
# Interpolated n-gram baseline. No gradients, same BPC metric.
uv run python -m src.compress --order 4

# Copy, induction, bracket, and entity probes for any checkpoint.
uv run python -m src.probes --checkpoint checkpoints/model.pt

# Implementation smoke test: build every architecture, one forward/backward,
# one short decode, and a checkpoint round-trip. No training.
uv run python scripts/smoke_models.py

# Structural parity: chunkwise SSM vs recurrent decode, VSA scan vs recurrence,
# fractal/NCA causality, and diffusion generation across a context boundary.
uv run python scripts/verify_radical.py
```

The comparison runner accepts the new architectures:

```bash
uv run python -m src.compare \
  --variants lru gla recursive mor lowrank mod local local-noattn local-lru-hist3 local-gla-hist3 value-residual fractal vsa nca mdlm \
  --seeds 1337
```

These models are not all parameter-matched to GPT: the recursive and fractal
models deliberately share weights, VSA trains only a readout, and the SSM
expansion factor changes the width. Always compare at the parameter and token
budgets reported in the table, not by architecture name alone.

Single runs use the normal pipeline:

```bash
uv run python -m src.pipeline --arch lru \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/lru.pt

uv run python -m src.evaluate --checkpoint checkpoints/lru.pt --test-stories 500
uv run python -m src.bench --checkpoint checkpoints/lru.pt --mode train
```

Notes:

- `mdlm` trains by masking tokens and predicting the clean sequence. The
  pipeline still passes the standard shifted `targets`, but the model uses
  `idx` as the clean sequence and ignores them. Its loss/BPC is a masked-token
  proxy, not the autoregressive next-token BPC; compare it as a separate
  objective, not as a drop-in number.
- `vsa` trains only the readout; the multi-scale phasor memory is fixed. It is
  a stronger version of the `fsm-r` reservoir, not a full backprop-trained
  model.
- `recursive` and `fractal` are deliberately small first probes, not
  reproductions of the Tiny Recursive Model or the MIT Fractal Generative
  Models.
- `recursive` and `fractal` reuse transformer blocks; `lru` and `gla` remove
  attention entirely; `nca` and `vsa` are not transformer-based.
- Negative results belong in [`docs/negative-results.md`](docs/negative-results.md).

## Checkpoints

Checkpoints are single files containing the model state dict, model config,
`stoi`/`itos` tokenizer mappings, step, loss history, and torch version. The
default model checkpoint is about 0.86 MB. They are written to `checkpoints/`
and ignored by git.

```python
import torch

checkpoint = torch.load(
    "checkpoints/model.pt", map_location="cpu", weights_only=True
)
print(checkpoint["config"], checkpoint["step"])
print(checkpoint["history"][-1])
```

There is intentionally no resume-from-checkpoint path.

## Outputs

| Path | Tracked | Contents |
| --- | --- | --- |
| `data/` | no | cached 3 MiB TinyStories slice |
| `checkpoints/` | no | model + tokenizer + config checkpoints |
| `logs/` | no | training stdout |
| `reports/` | yes | timestamped benchmark and evaluation JSON |

## Acceptance checks for the real run

| Check | Target |
| --- | --- |
| Initial train loss | 3.8 - 4.5 |
| Train loss at eval points | strictly decreasing |
| Final train loss | <= 2.0 |
| Final val loss | <= 2.5 |
| Final val perplexity | <= 12 |
| Generated sample | recognizable English/story structure |
| Checkpoint size | > 100 KB |
| Throughput | >= 300 tok/s |

Report the observed value and stop if any check fails. Do not tune
hyperparameters to force a pass.

These gates are calibrated for the character-level tokenizer. BPE runs have a
different token-level loss and perplexity; compare them by bits per character
and time to a target BPC instead of these loss thresholds.

## Project layout

```text
src/pipeline.py   data fetch, tokenizer, GPT, training, sampling
src/fsm.py        multi-scale synaptic attention + holographic reservoir
src/hybrid.py     GPT/FSM interleaved hybrid stack
src/cache.py      KV and recurrent decode caches
src/parity.py     exact/fast attention, scan, and cache parity harness
src/ssm.py        LRU and gated linear attention
src/recursive.py  recursive-depth transformer
src/mor.py        shared-stack mixture-of-recursions
src/lowrank.py    low-rank transformer
src/mod.py        mixture-of-depths token routing
src/local_gpt.py  local context embeddings / causal conv branches
src/local_ssm.py  LRU/GLA recurrence with local history embeddings
src/value_residual.py first-layer value residual attention
src/optim.py      Muon optimizer
src/prior.py      cached n-gram prior and distillation tables
src/fractal.py    two-level causal fractal hierarchy
src/vsa.py        multi-scale complex phasor memory
src/nca.py        causal neural cellular automaton
src/diffusion.py  masked discrete diffusion
src/compress.py   non-neural n-gram baseline
src/probes.py     copy/induction/bracket/entity probes
src/nn_utils.py   shared SDPA transformer pieces
src/tokenizer.py  char, byte, and byte-level BPE tokenizers
src/bags.py       bag batches and TST multi-hot/mean-CE loss
src/patch_model.py fixed-patch byte-level BLT-lite
src/runtime.py    automatic CUDA/MPS/CPU selection
src/evaluate.py   checkpoint evaluation, test split, samples
src/bench.py      train/inference/generate throughput benchmarks
src/compare.py    GPT vs FSM vs radical architectures runner
scripts/          CUDA setup, long-context runs, smoke/parity/research checks
docs/             attention plan, radical agenda, efficiency and research logs
infra/            Terraform EC2 provisioning + SSH experiment runner
reports/          timestamped benchmark, evaluation, and comparison JSON
```

## Intentional omissions

No resume logic, quantization, LoRA, AMP, `torch.compile`, W&B, CI, Docker, or
multiple model sizes. One small config, FP32 on CPU, CUDA, and MPS. The radical
architectures are intentionally minimal reference implementations, not optimized
kernels. BPE is available through the optional `tokenizers` dependency; the
default remains character-level.
