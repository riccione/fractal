# Efficiency probes: MoD, recursion, low-rank, and sparsity

Status: MoD-lite and low-rank implemented; recursive depth already existed.
This note screens four efficiency ideas at the repo's 0.2M-parameter scale. It
is a falsification exercise, not a scaling-law result.

## Why these four

All four try to buy quality per parameter, per FLOP, or per wall-clock second:

| Idea | Main saving | New parameters? | Status here |
| --- | --- | --- | --- |
| Mixture-of-Depths / early exit | skip whole blocks for easy tokens | tiny routers | MoD-lite implemented |
| Recursive depth / weight sharing | reuse blocks instead of adding layers | no | already implemented |
| Low-rank / structured weights | fewer weights per matrix | no (fewer) | low-rank implemented |
| 2:4 sparse training | sparse tensor-core throughput | no | not implemented |

The ranking for this repo is: **low-rank first, MoD second, recursion already
done, 2:4 last**. The reasons are below.

## 1. Mixture-of-Depths and early exit

**What it is.** A normal transformer spends the same compute on every token at
every layer. Mixture-of-Depths (MoD, Raposo et al. 2024, arXiv 2404.02258) adds
a per-layer router and a fixed capacity `k`. Only the top-k tokens go through
the block; the rest skip it through the residual connection. Because `k` is
chosen in advance, tensor shapes are static and the total FLOP budget is known.
Early exit is the inference-time cousin: stop updating a token (or a sequence)
when a confidence or halting head says it is done.

**What the evidence says.** The MoD paper reports parity with isoFLOP-optimal
baselines while using a fraction of the FLOPs per forward pass, with some
variants up to 50% faster to step and 66% faster in one 220M comparison. Its
best configuration was aggressive: **12.5% capacity on every other block**,
with the remaining blocks dense. Results cover 60M to 3B parameters. That is a
real result, but it is also far above this repo's 0.2M scale, and it relies on
efficient sparse/compact kernels and static shapes.

Early exit has weaker and more mixed evidence. A 2026 analysis (arXiv
2611.00983) finds that learned stopping heads beat confidence stopping by 7-8
points, but gain less than one point over the best mix of fixed exits at equal
cost, and sometimes lose. The effect also depends strongly on tokenization and
word segmentation, and the paper reports offline analysis rather than measured
speedups. So "easy tokens exit early" is plausible, but the win is not free.

**What this repo implements.** `src/mod.py` is a MoD-lite:

- one router per layer, expert-choice top-k per sequence;
- the first layer is dense by default, later layers keep a capacity fraction;
- selected tokens are compacted, run through the block with causal attention
  among the selected tokens, and scattered back with a sigmoid gate;
- skipped tokens keep their previous state;
- `last_active_counts` records the routed width per layer.

It is selected with `--arch mod --mod-capacity 0.5`. Add `--mod-all-layers` to
route the first layer too. It does not implement the paper's predictor-based
sampling path, a KV cache that stores only routed tokens, or depth-wise
batching during inference.

**What to expect here.** The theoretical saving is real: with four layers, a
dense first layer, and capacity 0.5, the model performs about 2.5 block
applications per token instead of 4. But at 64-dim and sequence 128, the
`topk`/`gather`/`scatter` overhead can eat the gain, especially on CPU. The
quality question is whether a 4-layer model with adaptive per-token depth beats
a plain 2- or 3-layer model at the same average compute. The 3-seed check below
answers that for this budget.

## 2. Recursive depth / weight sharing

**What it is.** Apply the same block (or a small stack) several times instead
of learning a unique block per layer. Parameters drop; depth and compute stay
controllable. If the number of passes is fixed, it is a fixed recursive
transformer. If a router decides how many passes each token gets, it becomes
MoR (see `docs/mixture-of-recursions-plan.md`).

**What the evidence says.** Weight sharing is the best-established idea in this
list. Universal Transformers and looped transformers show that recurrence in
depth can substitute for some unique layers. The 2025 Relaxed Recursive
Transformers work (Bae et al., ICLR 2025) shows that converted pretrained models
plus per-loop low-rank adapters recover most of the full model's quality, and
that early-exit depth-wise batching can give 2-3x inference throughput in
simulation. The caveat is the parameter-compute ratio: a shared block has fewer
parameters for the same width, so from-scratch training can underfit. MoR's
paper reports competitive quality with roughly 50% fewer parameters at equal
training FLOPs, but its gains are measured at 135M-1.7B, not 0.2M.

**What this repo has.** `src/recursive.py` (fixed passes, optional deep
supervision) and `src/mor.py` (adaptive recursion with expert-choice routing).
The earlier tiny screen found that fixed recursive 2 blocks x 2 passes reached
3.928 test BPC versus 3.885 for GPT 4L, with 0.113M versus 0.213M parameters and
4.7s versus 7.9s. That is the expected shape of the trade: slightly worse
quality, substantially fewer parameters and less wall-clock. It is not a free
win, but it is a useful efficiency point.

## 3. Low-rank and structured weights

**What it is.** Replace each dense matrix `W` with a product `W = U V`, where
`U` is `out x r` and `V` is `r x in`, with `r << min(in, out)`. For a 64-dim
model, rank 16 cuts the transformer matrices by about 3x relative to dense. The
embeddings and the tied output head stay dense.

**What the evidence says.** This is the most proven idea in the list. The 2026
native low-rank pretraining line (Spectron, Janson et al., ICML 2026, PMLR 306)
trains all non-embedding matrices low-rank from scratch and reports **24-51%
fewer parameters** and **34-37% less wall-clock** in some settings. The key
finding is that naive low-rank training is unstable because the spectral norm
of the update grows; spectral renormalization plus orthogonalization fixes it.
Related structured low-rank + Muon work reports about **45% faster full steps**
at 6.9B scale. Those are large-scale pretraining results with specialized
optimizers and kernels, not something a 0.2M CPU run can reproduce.

**What this repo implements.** `src/lowrank.py`:

- `LowRankLinear` with a rank-`r` bottleneck;
- low-rank qkv, attention output, MLP input, and MLP output;
- embeddings and LM head unchanged;
- a variance-preserving factorization init.

It is selected with `--arch lowrank --lowrank-rank 16`. It does **not** implement
Spectron's spectral renormalization, orthogonalization, or Muon. Aggressive
ranks may therefore train less stably or lose more quality than the paper's
recipe. The point of the probe is to measure the naive parameter/quality
frontier, not to claim the paper's speedups.

## 4. Sparse training and 2:4 sparsity

**What it is.** Constrain each group of four weights to have at most two
non-zeros, then use sparse tensor cores. The hardware can skip half the
multiply-adds, so the theoretical GEMM speedup is 2x.

**What the evidence says.** The gap between theory and practice is large.
S-STE reports about **1.18x end-to-end pretraining speedup** on GPT-2 with 2:4
sparsity and FP16, and about 1.32x on the FFN layer alone. PyTorch reports about
1.3x on a linear layer and **6% end-to-end wall-time reduction** for DINOv2
ViT-L. A 2025 PyTorch issue shows sparse semi-structured matmul can be *slower*
than dense on H100 for the small shapes used by real linear layers. The 2:4
path is a GPU tensor-core feature; on CPU there is no equivalent, so masked
dense weights cost the same as dense and sparse CSR/COO matmul is usually
slower at these sizes.

**Verdict for this repo.** Do not make it the first bet. It would require a GPU,
large GEMMs, a sparse-aware training recipe, and a fine-tuning/recovery phase.
At 64/256-wide layers on CPU it cannot pay for its bookkeeping. Worth watching
for inference on Ampere/Hopper-class hardware, not for the 0.2M CPU lab.

## Tiny comparison

Settings: 260 stories, 150 steps, batch 8, context 128, char tokenizer, one
seed (1337), 100 held-out test stories, 5 eval batches. This is a screening
run, not a quality claim. `block apps/token` is the average number of times a
token enters a transformer block; low-rank uses four blocks but cheaper
matrices, so its block count is not a FLOP estimate.

```bash
uv run python -m src.compare \
  --variants gpt gpt-2l gpt-3l recursive-1x4 recursive-2x2 \
    lowrank-r32 lowrank-r16 lowrank-r8 \
    mod-c33 mod-c50 mod-c75 mod-all-c50 \
  --seeds 1337 --stories 260 --steps 150 --eval-every 50 --batch 8 \
  --test-stories 100 --eval-batches 5 --threads 4
```

| variant | params | block apps/token | test BPC | Δ vs GPT-4L | train tok/s | batched infer tok/s | decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt` (4L) | 212,672 | 4.00 | 3.8252 | — | 41,542 | 122,320 | 583.3 |
| `gpt-3l` | 162,688 | 3.00 | 3.8286 | +0.0034 | 55,048 | 104,835 | 733.7 |
| `gpt-2l` | 112,704 | 2.00 | 3.8406 | +0.0154 | 88,162 | 279,480 | 987.9 |
| `recursive-1x4` | 62,976 | 4.00 | 3.9458 | +0.1206 | 31,705 | 123,940 | 576.7 |
| `recursive-2x2` | 112,832 | 4.00 | 3.8692 | +0.0440 | 41,971 | 71,133 | 570.1 |
| `lowrank-r32` | 147,136 | 4.00 (cheaper) | 3.8650 | +0.0398 | 33,774 | 124,466 | 514.0 |
| `lowrank-r16` | 81,600 | 4.00 (cheaper) | 3.8690 | +0.0438 | 33,176 | 125,562 | 426.1 |
| `lowrank-r8` | 48,832 | 4.00 (cheaper) | 3.9392 | +0.1140 | 36,646 | 98,981 | 552.8 |
| `mod-c33` | 212,932 | 2.03 | 3.8306 | +0.0054 | 52,758 | 166,907 | 123.0 |
| `mod-c50` | 212,932 | 2.50 | 3.8287 | +0.0035 | 33,252 | 152,140 | 290.5 |
| `mod-c75` | 212,932 | 3.25 | 3.8238 | -0.0014 | 29,652 | 80,607 | 404.4 |
| `mod-all-c50` | 212,932 | 2.00 | 3.8813 | +0.0561 | 41,239 | 167,439 | 378.6 |

The throughput columns are a single 10-iteration measurement and moved with
host load during these runs; treat them as directional. The BPC columns are the
more stable signal. The 3-seed check below uses paired deltas against GPT-4L to
remove seed-level difficulty variation.

### Reading the table

**Depth is nearly free to remove at this budget.** In the 3-seed paired check,
GPT-3L is only **+0.003 ± 0.003 BPC** worse than GPT-4L, and GPT-2L is
**+0.011 ± 0.003**. At 150 steps on 260 stories the model is not depth-limited;
the fourth layer buys almost nothing.

**Fixed recursion trades quality for parameters.** `recursive-2x2` is 0.044 BPC
worse than GPT-4L with 47% fewer parameters; `recursive-1x4` is 0.121 worse. The
2x2 model is a reasonable parameter-efficient point, but it is dominated by the
dense 2L control on both BPC and parameters. This is the same story as the
earlier MoR screen: weight sharing helps size, not quality per parameter, at
0.2M.

**Naive low-rank is not a free parameter win.** Ranks 32 and 16 lose about
0.04 BPC with 31% and 62% fewer parameters, and both are slower than GPT-4L on
CPU because two small matmuls replace one larger one. Rank 8 loses 0.114 BPC.
A dense 3L at 0.163M beats lowrank-r32 at 0.147M, so the low-rank model is
dominated at this scale. This does not refute Spectron/Muon; it shows that the
stabilization and large-GEMM assumptions matter.

**MoD's single-seed signal did not survive.** Seed 1337 made `mod-c33` look
like a GPT-3L/4L match (+0.005), but the 3-seed paired check puts it at
**+0.018 ± 0.010 BPC** and `mod-c50` at **+0.014 ± 0.011**. That is worse than
the dense 2L control (+0.011 ± 0.003), with twice the parameters and lower
wall-clock throughput. The router is also unstable at this budget: the c33
delta ranges from +0.005 to +0.030 across the three seeds. The theoretical
compute reduction is real — about 2.0-2.5 block applications instead of 4 — but
it does not translate into quality or wall-clock at 0.2M. The all-routed c50
variant is worse still (3.881 on seed 1337), so the dense first layer matters.
Treat MoD as a larger-scale/GPU candidate, not a 0.2M CPU win.

**2:4 sparsity was not run.** It is a GPU tensor-core feature. At 64/256-wide
CPU layers, masked dense weights are the same speed and sparse matmul is
usually slower; the literature's 1.2-1.6x gains are for large GPU GEMMs and a
full sparse training recipe.

### Key comparison, three seeds

The first table is a broad single-seed sweep. The key variants were rerun on
seeds 1338 and 1339 and combined with seed 1337. Deltas are paired by seed
against GPT-4L, which removes seed-level difficulty variation. BPC is mean ±
population std over three seeds; throughput is the median of three noisy
10-iteration measurements.

| variant | params | block apps/token | test BPC | Δ vs GPT-4L (paired) | train tok/s | decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt` (4L) | 212,672 | 4.00 | 3.8119 ± 0.0168 | — | 27,824 | 416.0 |
| `gpt-3l` | 162,688 | 3.00 | 3.8147 ± 0.0192 | +0.0028 ± 0.0026 | 55,048 | 510.9 |
| `gpt-2l` | 112,704 | 2.00 | 3.8233 ± 0.0175 | +0.0114 ± 0.0032 | 80,943 | 954.7 |
| `mod-c33` | 212,932 | 2.03 | 3.8297 ± 0.0185 | +0.0178 ± 0.0099 | 35,107 | 123.0 |
| `mod-c50` | 212,932 | 2.50 | 3.8263 ± 0.0214 | +0.0144 ± 0.0107 | 24,290 | 290.5 |

The practical ranking at this budget is **GPT-3L ≈ GPT-4L > GPT-2L > MoD**.
The dense 3L is the best efficiency point: nearly GPT-4L quality with 25% fewer
parameters and roughly 2x the training throughput. MoD's FLOP reduction is
real, but the CPU wall-clock and quality both lose. Low-rank and fixed
recursion are not competitive at this scale either, though low-rank remains
the most promising path once the Spectron/Muon recipe and larger GEMMs are in
play.

## Repo integration

- `src/mod.py`: MoD-lite, `--arch mod`, `--mod-capacity`, `--mod-all-layers`.
- `src/lowrank.py`: low-rank GPT, `--arch lowrank`, `--lowrank-rank`.
- `src/recursive.py`: existing fixed recursive depth, `--arch recursive`.
- `src/mor.py`: existing adaptive recursive depth, `--arch mor`.
- `src/compare.py`: variants `gpt-2l`, `gpt-3l`, `recursive-1x4`,
  `recursive-2x2`, `lowrank-r32`, `lowrank-r16`, `lowrank-r8`, `mod-c33`,
  `mod-c50`, `mod-c75`, `mod-all-c50`.
- `scripts/verify_radical.py`: low-rank parameter reduction and causality, MoD
  routing width and router gradients.
- `scripts/smoke_models.py`: forward/backward, generation, and checkpoint
  round-trip for both new architectures.

## What to try next

1. **Low-rank with stabilization.** Add spectral renormalization or an
   orthogonalized update before scaling the rank down further. This is the most
   promising follow-up because the parameter reduction is large and the
   optimizer fix is well documented.
2. **Recursive + low-rank.** The Relaxed Recursive Transformer result suggests
   per-loop low-rank adapters are a better use of a small parameter budget than
   a single shared block. A `--arch recursive --recursive-blocks 1` model with a
   rank-4 adapter per pass is a natural next probe.
3. **MoD with static shapes.** A dense masked implementation avoids
   gather/scatter and may be faster on CPU even though it does not reduce FLOPs;
   measure it before claiming a wall-clock win.
4. **Early exit at inference.** Add a confidence/halting head and depth-wise
   batching only if a larger-scale MoD run shows a positive quality signal.
5. **2:4 on GPU.** Only after a larger model and a larger token budget; use a
   proper sparse training recipe and report end-to-end wall time, not peak
   tensor-core throughput.

## Caveats

- The broad single-seed sweep is screening noise. The key depth/MoD comparison
  uses three seeds and paired deltas; the low-rank and recursion rows are still
  one seed.
- A BPC difference of a few hundredths is not meaningful without seeds. Use the
  paired deltas, not the marginal means, for the key comparison.
- The comparison is not isoFLOP across all variants; parameter sharing and
  routing change the actual number of block applications.
- MoD's top-k router is non-causal over the sequence (expert-choice leakage),
  just like MoR's first version. Do not read the BPC as a clean causal result.
- Low-rank here is naive. A negative result does not refute Spectron or Muon.
