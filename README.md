# fractal

A minimal, CPU-only character-level GPT pipeline for a small slice of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). This is a
verification harness: the goal is to prove that data loading, tokenization,
training, checkpointing, and sampling work end to end on a laptop. It is not
tuned for model quality.

## Hardware target

- ThinkPad T480, Intel i5-8350U: 4 physical cores / 8 threads, no GPU.
- CPU FP32 only: no CUDA, MPS, XPU, `torch.compile`, AMP, bf16, or Flash Attention.
- Training defaults to `torch.set_num_threads(4)`.

The measured forward+backward rate for the default model on this machine is
about **34.6k tok/s** (batch 16 x 128 tokens), well above the 300 tok/s gate.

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

## Data

The pipeline sends a single HTTP range request for the first **3 MiB** of
`TinyStories-train.txt` and caches it at `data/tinystories_slice.txt`. It never
downloads the full 1.9 GB corpus. Stories are split on the dataset's
`<|endoftext|>` separator; the incomplete story at the byte-range boundary is
discarded.

The 2000-story slice used by the real run is about 3.14M cached characters,
split 90/10 by story into 1.53M train characters and 165k validation characters.
Delete `data/` to force a refetch.

## Tokenizer

Character-level: a sorted `char -> int` mapping built from the selected stories.
No BPE, no `tokenizers`, no `tiktoken`.

## Model

A small decoder-only transformer:

- pre-layer-norm blocks with learned token and position embeddings
- explicit causal mask (no SDPA/Flash Attention)
- 4x GELU MLP
- weight-tied output head
- 4 layers, 4 heads, 64-dim, context window 128, dropout 0

With the 79-character vocab from the 2000-story slice this is **0.213M
parameters**. The architecture is overridable with `--n-layer`, `--n-head`,
`--n-embd`, and `--block-size`.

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

## Throughput benchmark

The benchmark measures forward+backward `tok/s` and `ms/step` on random token
batches with the same model configuration. The default `--vocab-size 79` matches
the 2000-story slice. It warms up for 5 steps and times 20 steps by default:

```bash
uv run python -m src.bench
```

Each run writes a timestamped report to `reports/bench_YYYYmmdd-HHMMSS.json`
containing the model config, parameter count, thread count, torch version, host,
git commit, timings, and the command used. Reports are tracked in git so runs
can be compared later.

```bash
for f in reports/bench_*.json; do
  jq -r '"\(.timestamp)  \(.tok_per_s) tok/s  \(.ms_per_step) ms/step  \(.git_commit)"' "$f"
done
```

Useful options: `--batch`, `--iters`, `--warmup`, `--vocab-size`, and
`--report-dir`.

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
| `reports/` | yes | timestamped benchmark JSON |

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

## Project layout

```text
src/pipeline.py   data fetch, tokenizer, model, training, sampling
src/bench.py      forward+backward throughput benchmark
reports/          timestamped benchmark JSON
```

## Intentional omissions

No resume logic, BPE, quantization, LoRA, AMP, `torch.compile`, Flash Attention,
CUDA, W&B, tests, CI, Docker, or multiple model sizes. One small config, CPU
FP32.
