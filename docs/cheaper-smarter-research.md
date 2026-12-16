# Cheaper and smarter training: research log

Status: screening sprint complete; one clear direction and several negatives.
Protocol: 260-story TinyStories slice, char tokenizer, 4-layer/4-head/64-dim
GPT (0.213M params), batch 8, context 128, 150 steps, 100 held-out test stories.
The broad screen used one seed (1337); the key comparison was repeated on seeds
1337, 1338, and 1339. All numbers are bits per character (test BPC, lower is
better).

This is a screening lab, not a scaling law. The result to trust is the shape of
the effect, not the third decimal place.

## TL;DR

The best direction from this sprint is **not** a new attention mixer or another
parameter-sharing trick. It is:

1. **Give the tiny model cheap local context directly** — learned embeddings of
   the previous 3 tokens (a neural n-gram input feature). It adds 6.3% params
   and almost no compute, but cuts test BPC from **3.837 to 2.976** at the same
   steps with tuned AdamW, and from **3.351 to 2.565** with Muon/Nesterov.
2. **Tune the optimizer properly and use orthogonalized updates for hidden
   matrices** — AdamW at `1e-3` instead of the historical `3e-4` is almost free
   and cuts BPC from **3.837 to 3.488**. Adding Muon + Nesterov on the 2D hidden
   weights pushes plain GPT to **3.351** and the local-feature model to
   **2.565**. Muon's CPU optimizer overhead is real at this scale; the gain is
   in sample efficiency, not always wall-clock.
3. **Use the cheap n-gram model as a training-time teacher, not as an inference
   prior** — soft-target distillation from a 0.8s n-gram fit improves the pure
   transformer, and lifts the local-feature model from **2.565 to 2.456**
   (paired improvement **−0.109 ± 0.016 BPC** across three seeds). The final
   model is a standalone neural model; the teacher is not needed at inference.

The cheapest model reaches the baseline's final validation quality at roughly
**50 steps / ~1.5s** instead of **150 steps / ~4.6s**, and ends far better.
Follow-up: the attention-free follow-up in
[`docs/non-transformer-research.md`](non-transformer-research.md) shows that a
159k-param no-attention local MLP with the same ideas reaches **2.4184 ± 0.0278**
and trains in about half the wall time.

## Three-seed confirmation

Same data, steps, and evaluation for every row. `Δ vs GPT` is the paired delta
by seed. Throughput is a noisy median of three short runs; BPC is the stable
signal.

| variant | params | test BPC | Δ vs GPT-4L | train tok/s |
| --- | ---: | ---: | ---: | ---: |
| `gpt` (AdamW 3e-4) | 212,672 | 3.8367 ± 0.0157 | — | 31,489 |
| `adam-1e3` | 212,672 | 3.4879 ± 0.0154 | −0.3488 ± 0.0113 | 30,815 |
| `gpt-wide66-adam1e3` (param control) | 225,654 | 3.4775 ± 0.0181 | −0.3591 ± 0.0132 | 30,069 |
| `muon-nest` + AdamW 1e-3 | 212,672 | 3.3507 ± 0.0145 | −0.4859 ± 0.0173 | 25,276 |
| `muon-nest-gpt-wide66` (param control) | 225,654 | 3.3459 ± 0.0185 | −0.4908 ± 0.0173 | 24,789 |
| `local-bigram` (history 1, Adam 1e-3) | 217,152 | 3.1187 ± 0.0304 | −0.7180 ± 0.0159 | 32,762 |
| `local-hist3` (history 3, Adam 1e-3) | 226,112 | 2.9757 ± 0.0252 | −0.8610 ± 0.0105 | 31,054 |
| `muon-nest-local-hist3` | 226,112 | 2.5646 ± 0.0300 | −1.2720 ± 0.0272 | 24,477 |
| `muon-nest-local-hist3` + n-gram distill | 226,112 | **2.4558 ± 0.0201** | **−1.3809 ± 0.0261** | 20,678 |

The parameter-matched controls matter. A dense GPT with 225.7k params
(`gpt-wide66`) is essentially no better than the 212.7k baseline (3.4775 vs
3.4879) and still far worse than the 226.1k local-history model (2.9757). The
gain is architectural/inductive, not simply extra capacity.

The deepest ablation is the history length. With AdamW 1e-3 on seed 1337:
history 1 = 3.128, history 2 = 3.034, history 3 = 2.986, history 4 = 3.031,
history 5 = 2.989. With Muon-Nesterov: history 1 = 2.865, history 2 = 2.614,
history 3 = 2.540, history 4 = 2.563, history 5 = 2.561. **Three previous-token
embeddings is the sweet spot**; more is not better at this budget.

## What was tried

### 1. Local context embeddings (positive, best result)

`src/local_gpt.py`, `--arch local --local-mode bigram --local-history 3`.

The input is the standard token + position embedding plus a sum of learned
embeddings of the previous `h` tokens:

```text
x_t = wte(tok_t) + wpe(t) + sum_{k=1..h} prev_embed[k](tok_{t-k})
```

with a special start token for positions before the window. `history=1` is a
learned bigram feature; `history=3` gives direct access to a 4-token local
window. This is not a fixed n-gram prior: the tables are trained by gradient
descent with the rest of the model. In this transformer variant it is not an
attention replacement — the transformer blocks are unchanged; the follow-up in
[`docs/non-transformer-research.md`](non-transformer-research.md) removes
attention and shows that the local history alone carries most of the signal at
this scale.

Why it helps: at 0.2M params and 150 steps, attention spends much of its
capacity rediscovering local character transitions. The history embeddings
supply that signal directly, and the attention/MLP can spend capacity on
longer-range structure. It is a tiny version of the "token-shift" / local
feature idea used by convolutional and state-space language models.

Related local variants (seed 1337, AdamW 1e-3):

| variant | params | test BPC | note |
| --- | ---: | ---: | --- |
| `gpt` baseline (3e-4) | 212,672 | 3.8474 | control |
| `adam-1e3` | 212,672 | 3.5086 | tuned-LR control |
| `local-conv` (causal depthwise, k=3) | 214,212 | 3.3422 | helps, costs more |
| `local-conv5` (k=5) | 214,724 | 3.3090 | helps more, costs more |
| `local-bigram` (history 1) | 217,152 | 3.1281 | strong, cheap |
| `local-both` (bigram + conv k=3) | 218,692 | 3.1029 | marginal over bigram, slower |
| `local-bias-only` (previous-token logit bias) | 217,502 | 3.4392 | weaker than input embedding |
| `local-bigram-bias` | 221,982 | 3.1280 | no extra gain over bigram |

The conv branch is a real but expensive win on CPU. The previous-token output
bias is redundant once the previous-token input embedding is present. The
input embedding is the efficient choice.

### 2. Optimizer: tuned AdamW, Muon, and Nesterov (positive with caveats)

`src/optim.py`, `--optimizer muon --muon-lr 0.01 --muon-nesterov`.

Muon orthogonalizes the momentum buffer of 2D hidden matrices with five
Newton-Schulz iterations; embeddings, the tied output head, and 1D parameters
remain on AdamW. The repo's baseline AdamW LR (`3e-4`) was tuned for longer
runs. At 150 steps, LR tuning alone was the single largest optimizer effect:

| optimizer | test BPC (seed 1337) | note |
| --- | ---: | --- |
| AdamW 3e-4 (baseline) | 3.8474 | historical default |
| AdamW 5e-4 | 3.6361 | |
| AdamW 1e-3 | 3.5086 | |
| AdamW 2e-3 | 3.4986 | |
| Muon lr 0.01, Adam 3e-4 | 3.8010 | small gain, slower |
| Muon lr 0.02, Adam 3e-4 | 3.8243 | |
| Muon lr 0.05, Adam 3e-4 | 3.8584 | |
| Muon lr 0.01, Adam 1e-3 | 3.4150 | |
| Muon + Nesterov, lr 0.01, Adam 1e-3 | 3.3711 | best one-seed |
| Muon + Nesterov, lr 0.01, Adam 1e-3, NS steps 3 | 3.4269 | slightly worse BPC, less overhead |

Two cautions:

- The apparent Muon win at first was mostly the AdamW-side LR on embeddings and
  head. With a fixed AdamW 3e-4, Muon's gain was small. Always compare against
  a tuned AdamW control.
- At 0.2M on CPU, Newton-Schulz is a measurable fraction of step time. Muon
  improves quality per token/step, but it was roughly 10-30% slower per step in
  these short runs. On GPU or at larger widths the optimizer overhead is
  amortized; at this scale the higher-LR AdamW model is often the better
  wall-clock deal.

The parameter-matched wide-GPT controls (225.7k params) are again relevant:
Muon-Nesterov gets 3.3459 on them versus 2.9757 for plain `local-hist3` with
AdamW 1e-3. Optimizer gains and local-feature gains stack.

### 3. N-gram prior: excellent teacher, poor inference prior (mixed)

`src/prior.py`, `--arch local`/`--arch gpt` + distillation variants.

An interpolated absolute-discount n-gram fit on the training tokens (order 4,
0.8s on 186k tokens) alone reaches **1.9725 test BPC**, far below any 0.2M
neural model at this budget. It is a very cheap teacher. Three ways to use it
were tested:

**A. Additive logit prior** — `logits = transformer_logits + alpha * log P_ngram`.

| prior order | prior alone test BPC | fixed hybrid (seed 1337) | half-alpha hybrid | anneal-to-zero pure model |
| --- | ---: | ---: | ---: | ---: |
| 2 | 2.5486 | 2.5583 | 2.6626 | 3.8519 (hybrid 3.0426) |
| 3 | 2.0908 | 2.1122 | 2.1844 | 4.0792 (hybrid 2.4498) |
| 4 | 1.9725 | 2.0099 | 2.0619 | 4.0841 (hybrid 2.3161) |

The hybrid never beat the prior alone, and annealing the prior to zero hurt the
pure transformer badly. The prior is so confident on train that it masks the
transformer's own learning, and the transformer's residual overfits the
prior's train-set memorisation rather than generalising. Confirmed on top of
the strong `local-hist3 + Muon` model as well: fixed prior hybrid = 2.0076
(seed 1337) versus 1.9725 prior alone.

**B. Soft-target distillation** — train the pure transformer with

```text
loss = CE(student_logits, true_next_token)
     + beta * CE(softmax(ngram_log_probs), softmax(student_logits))
```

The student is evaluated alone at inference. This is different from the
additive prior: gradients are not suppressed on tokens the teacher gets right,
and there is no double-counting at test time.

| model | beta | test BPC (seed 1337) |
| --- | ---: | ---: |
| `adam-1e3` | 0 | 3.5086 |
| `adam-1e3` + n-gram distill | 0.5 | 3.4807 |
| `adam-1e3` + n-gram distill | 1.0 | 3.4703 |
| `muon` (non-Nesterov) on GPT | 0 | 3.4150 |
| `muon-nest` on GPT | 0 | 3.3711 |
| `muon` + n-gram distill (non-Nesterov) | 0.5 | 3.3785 |
| `muon-nest-local-hist3` | 0 | 2.5400 |
| `muon-nest-local-hist3` + distill | 0.5 | 2.4761 |
| `muon-nest-local-hist3` + distill | 1.0 | **2.4304** |

Three-seed paired confirmation of the last row versus `muon-nest-local-hist3`
(no distill): **−0.1088 ± 0.0155 BPC**, i.e. 2.4558 versus 2.5646 absolute.
The teacher is fit on train tokens only and is used only during training; the
deployed model is the standalone transformer. The prior table for fast batching
is 49 MiB for the train split (21k unique contexts, 55k count entries); the
count table itself is small, and a production implementation would compute
distributions on demand or stream the counts.

**C. Prior-annealed curriculum** — train with the prior, decay its weight to
zero, then recover without it. This consistently left the pure transformer
behind the baseline (4.08 vs 3.51 at both 3e-4 and 1e-3 AdamW), even though
the hybrid during training was excellent. Treat this as a negative.

### 4. Value residuals (neutral)

`src/value_residual.py`, `--arch value-residual`.

ResFormer-style learned convex fusion of the first layer's value with each
later layer's value (`mode=residual`) and SVFormer-style shared value
(`mode=shared`, fewer parameters). Seed 1337:

- `value-residual` with AdamW 3e-4: 3.8458 vs GPT 3.8474.
- `value-residual` with AdamW 1e-3: 3.5102 vs `adam-1e3` 3.5086.
- `value-shared` with AdamW 3e-4: 3.8484 vs GPT 3.8474.

No quality gain at 0.2M / 150 steps. The shared variant does reduce parameters
(and would reduce KV cache), so it may be useful for memory on a larger model,
but it is not a quality lever here.

### 5. EMA weight averaging (negative at this budget)

`--variants gpt-ema95 gpt-ema99` in the research harness. Exponential moving
average of model weights with decay 0.95 and 0.99:

- GPT: 3.8474
- EMA 0.95: 3.9299
- EMA 0.99: 4.4068

At 150 steps the loss is still moving fast enough that an exponential average
lags behind the final iterate. EMA might still help at longer horizons or
near convergence, but it is not a free shortcut here. A bias-corrected or
tail-only average is a reasonable follow-up, not a result yet.

### 6. Ideas considered but not run this sprint

Documented so they are not lost:

- **Multi-token prediction / lookahead heads.** Literature is mixed for small
  models; Meta's 2024 MTP work found degradation on small LMs, and BabyLM 2025
  needed a curriculum to recover gains. Worth a tiny curriculum test later.
- **Prior-guiding Mixture-of-Depths.** Use n-gram entropy to route tokens to
  the transformer instead of learning a router. The prior is cheap and stable,
  and MoD's learned router was unstable in the previous screen. A promising
  next experiment, but a larger implementation than this sprint.
- **Context-length curriculum.** Train at 32/64/128-token windows in
  succession to spend less compute early. Simple to add; not run yet.
- **Data curriculum / hard-token mining.** Order or weight examples by n-gram
  surprisal so the transformer sees the hard residual cases first.
- **Hashed trigram embeddings.** Full trigram tables are too large; hashing
  token pairs into a fixed bucket table could capture more local context than
  history 3 without linear parameter growth. (History 4/5 already stopped
  helping with separate tables.)
- **Hyper-connections / wider residual streams.** Known cheap architectural
  boosts; not implemented here.
- **Learning-rate warmup and decay.** This sprint used constant LRs; schedules
  could improve the high-LR/Muon results and stability.
- **JEPA / latent-prediction auxiliary loss, Titans-lite test-time memory,
  predictive-coding/backprop-free training.** Still at the design stage in
  `docs/radical-experiments.md`; they need custom loops and are higher risk.
- **2:4 structured sparsity.** Still a GPU tensor-core bet, not a CPU/small
  model lever; see `docs/efficiency-probes.md`.
- **Retrieval / kNN-LM.** The n-gram prior is a compact non-neural memory; a
  learned kNN or retrieval memory is a bigger version of the same hypothesis.

## Time-to-quality

From the three-seed histories (mean validation BPC at each evaluation point):

| variant | step 50 | step 100 | step 149 | final test |
| --- | ---: | ---: | ---: | ---: |
| `gpt` | 4.679 @ 1.50s | 4.169 @ 3.04s | 3.891 @ 4.58s | 3.837 |
| `adam-1e3` | 3.937 @ 1.68s | 3.645 @ 3.40s | 3.559 @ 5.02s | 3.488 |
| `local-hist3` | 3.840 @ 1.86s | 3.293 @ 3.43s | 3.047 @ 5.12s | 2.976 |
| `muon-nest-local-hist3` | 3.705 @ 2.11s | 2.937 @ 4.22s | 2.625 @ 6.42s | 2.565 |
| `muon-nest-local-hist3` + distill | 3.648 @ 2.30s | 2.825 @ 4.59s | 2.496 @ 7.73s | **2.456** |
| `muon-local-noattn-mlp` (attention-free) | 3.634 @ 1.33s | 2.893 @ 2.30s | 2.588 @ 3.33s | 2.534 |
| `muon-distill-local-noattn-mlp` (attention-free) | 3.578 @ 1.18s | 2.788 @ 2.41s | 2.467 @ 3.52s | **2.418** |
| `muon-nca` (50k params) | 3.975 @ 1.32s | 3.221 @ 2.51s | 2.835 @ 3.78s | 2.779 |

`local-hist3` already beats the baseline's final validation quality by step 50
(~1.9s versus ~4.6s), using roughly one-third of the training tokens. The
attention-free MLP is faster still: it reaches 2.418 test BPC in 3.5s, already
beating the baseline's final validation quality at 1.2s. On this CPU, high-LR
AdamW + local history is the cheapest way to a given quality; Muon +
distillation gives the best quality at a fixed step budget. See
[`docs/non-transformer-research.md`](non-transformer-research.md) for the
non-transformer follow-up.

## Reproduction

Broad one-seed screen:

```bash
PYTHONPATH=. uv run python scripts/research_cheaper.py \
  --variants gpt adam-5e4 adam-1e3 adam-2e3 \
    muon-lr01 muon-nest-lr02 muon-nest-lr01-adam1e3 \
    value-res value-shared prior-fixed prior-anneal prior-recover \
    local-conv local-conv5 local-bigram local-both \
  --seeds 1337 --stories 260 --steps 150 --eval-every 50 \
  --batch 8 --eval-batches 5 --test-stories 100 --threads 4
```

Three-seed confirmation:

```bash
PYTHONPATH=. uv run python scripts/research_cheaper.py \
  --variants gpt adam-1e3 local-bigram local-hist3 \
    muon-nest-lr01-adam1e3 muon-nest-lr01-local-hist3 \
    muon-nest-lr01-local-hist3-distill-b1 \
    gpt-wide66-adam1e3 muon-nest-gpt-wide66 \
  --seeds 1337 1338 1339 --stories 260 --steps 150 --eval-every 50 \
  --batch 8 --eval-batches 5 --test-stories 100 --threads 4
```

Pipeline example of the best standalone architecture/optimizer combination:

```bash
uv run python -m src.pipeline \
  --arch local --local-mode bigram --local-history 3 \
  --optimizer muon --muon-lr 0.01 --muon-nesterov --learning-rate 1e-3 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/local_hist3_muon.pt
```

Tensor-level checks:

```bash
PYTHONPATH=. uv run python scripts/verify_research.py
```

## Files added

- `src/local_gpt.py`: `LocalGPT` and `LocalConfig` (history embeddings, conv
  branch, bigram logit bias, attention-free mode).
- `src/local_ssm.py`: LRU/GLA recurrent models with local history embeddings.
- `src/nca.py`: optional previous-token history embeddings for the cellular
  automaton model.
- `src/optim.py`: Muon optimizer and `build_muon_optimizers`.
- `src/prior.py`: cached interpolated n-gram prior tables.
- `src/value_residual.py`: ResFormer/SVFormer-style GPT variants.
- `scripts/research_cheaper.py`: the tiny screening harness used above.
- `scripts/verify_research.py`: checks prior parity, Muon steps, causality, and
  value-residual parameter counts.
- Pipeline/bench/compare wiring for `--arch local`, `--arch local-ssm`,
  `--arch value-residual`, `--nca-history`, and `--optimizer muon`.

## Caveats and next experiments

- **Single tiny corpus and budget.** 260 stories, 150 steps, char vocab 69,
  0.2M params. Do not read this as a scaling law. The main effects (history
  embeddings, LR, distillation) should be rechecked on 2,000 stories, 2,000
  steps, multiple seeds, and at least one GPU run.
- **BPE is a different regime.** The local-history embedding table is cheap for
  a 69-char vocabulary; a BPE vocabulary of 8-16k would make per-history tables
  large. Test a **hashed** or small-dimension local context embedding, or the
  causal depthwise conv branch, for BPE. The n-gram teacher also becomes
  sparser with larger vocabularies.
- **The n-gram teacher is train-only.** It never sees test data, and
  distillation improves a pure model. Still, verify that the gain survives
  longer training and larger data; cheap statistical teachers can overfit
  small training sets.
- **Muon's CPU overhead.** At wider models/larger batches or on GPU, Muon's
  Newton-Schulz cost is amortised. This screen does not establish a wall-clock
  win at larger scale. Test NS steps 3 vs 5 and batched/compiled implementations.
  Also note a fixed implementation detail: an early version of the Muon split
  excluded only `wte`, `wpe`, and `lm_head` by name and accidentally applied
  Muon to local-history embedding tables. `split_muon_parameters` now excludes
  every `nn.Embedding`; all Muon+local numbers in this document are after that
  fix (they are about 0.05 BPC worse than the buggy run, as expected).
- **High-LR stability.** 1e-3/2e-3 was best at 150 steps; check longer horizons,
  warmup, and cosine decay. A high LR that wins early can diverge later.
- **No inference-speed claim for local embeddings.** History embeddings add a
  few lookup/adds and a slightly larger embedding table, but the main speed win
  measured here is sample efficiency, not a faster forward pass.
- **Next three experiments** I would run, in order: (1) `local-hist3` +
  n-gram distill + Muon at 2,000 stories/2,000 steps and 3 seeds; (2) hashed
  local-context embeddings on BPE; (3) prior-guided sparse compute / early-exit
  routing, now that the cheap prior is trained and the router can be stable.
