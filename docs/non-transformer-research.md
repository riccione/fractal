# What if we don't use transformers? — tiny screening results

Status: screening sprint complete. Follow-up to
[`docs/cheaper-smarter-research.md`](cheaper-smarter-research.md).

Protocol is the same as the previous sprint: 260-story TinyStories slice, char
tokenizer, batch 8, context 128, 150 steps, 100 held-out test stories, test
BPC (lower is better). Broad screens used one seed (1337); the final comparison
was repeated on seeds 1337, 1338, and 1339.

## TL;DR

At this tiny scale, **attention is not the bottleneck**. A local-context
model with no attention at all beats the local-context transformer:

- **No-attention MLP + history 3 + Muon + n-gram distillation**: **2.4184 ±
  0.0278** test BPC, 159,040 params, ~3.5s for 150 steps.
- Local-context transformer + Muon + distillation: 2.4558 ± 0.0201, 226,112
  params, ~7.8s.
- Plain GPT baseline: 3.8367 ± 0.0157, 212,672 params.
- **NCA (cellular automaton) with only 50k params** reaches 2.7788 ± 0.0255
  with Muon, and 63,936 params + history + distillation reaches 2.6665 ± 0.0300.
- The pure non-neural 4-gram prior is still the single strongest model at this
  budget (1.9725 test BPC), confirming that local statistics dominate.

The no-attention MLP is effectively a position-dependent neural 4-gram: with
history 3 and no attention/conv, position `t` only sees tokens `t..t-3`. It
cannot do long-range context at all, yet it matches/beats the transformer here.
That is the most important caveat: this result says attention is unnecessary
for 0.2M-param local TinyStories at 150 steps, not that attention is useless on
long-range or recall tasks.

## Three-seed comparison

| variant | params | test BPC | Δ vs GPT | approx. train time |
| --- | ---: | ---: | ---: | ---: |
| `gpt` + AdamW 3e-4 | 212,672 | 3.8367 ± 0.0157 | — | 4.6s |
| `adam-1e3` | 212,672 | 3.4879 ± 0.0154 | −0.3488 ± 0.0113 | 5.0s |
| `local-hist3` transformer + Adam 1e-3 | 226,112 | 2.9757 ± 0.0252 | −0.8610 ± 0.0105 | 5.2s |
| transformer `muon-nest-local-hist3` | 226,112 | 2.5646 ± 0.0300 | −1.2720 ± 0.0272 | 6.5s |
| transformer `muon-nest-local-hist3` + distill | 226,112 | 2.4558 ± 0.0201 | −1.3809 ± 0.0261 | 7.8s |
| **`muon-local-noattn-mlp`** (no attention) | **159,040** | **2.5342 ± 0.0197** | −1.3025 ± 0.0146 | **3.3s** |
| **`muon-distill-local-noattn-mlp`** | **159,040** | **2.4184 ± 0.0278** | **−1.4183 ± 0.0172** | **3.5s** |
| `muon-distill-noattn-mlp-hist5` | 168,000 | 2.4207 ± 0.0285 | −1.4160 ± 0.0237 | 4.5s |
| `muon-nca` (4 steps, no history) | 50,496 | 2.7788 ± 0.0255 | −1.0579 ± 0.0228 | 3.8s |
| `muon-distill-nca-hist3` | 63,936 | 2.6665 ± 0.0300 | −1.1702 ± 0.0261 | 4.5s |

Paired by seed, the no-attention MLP is **0.0305 ± 0.0126 BPC better** than the
transformer with Muon, and **0.0374 ± 0.0245 BPC better** after distillation,
while having 30% fewer parameters and roughly 2x higher training throughput.
History 5 did not beat history 3.

## Existing non-transformer models

One-seed screen (seed 1337), AdamW 1e-3 unless noted, all at the same 150-step
budget:

| model | params | test BPC | train tok/s | note |
| --- | ---: | ---: | ---: | --- |
| GPT baseline (AdamW 3e-4) | 212,672 | 3.8474 | 31,820 | control |
| GPT AdamW 1e-3 | 212,672 | 3.5086 | 31,184 | tuned control |
| local-hist3 transformer | 226,112 | 2.9858 | 33,064 | previous best |
| `fsm-la` (multi-scale linear memory) | 212,704 | 3.2413 | 6,720 | 22.9s; with Muon: **2.6890** |
| `lru` (diagonal recurrence) | 137,920 | 3.4699 | 18,907 | 8.1s |
| `gla` (gated linear attention) | 170,688 | 3.3995 | 8,939 | 17.2s |
| `nca` (causal cellular automaton, 4 steps) | 50,496 | 3.2173 | 47,049 | 3.3s; with Muon: **2.7592** |
| `nca` 8 steps | 50,496 | 3.2746 | 20,729 | more steps did not help here |
| `nca` kernel 5 | 50,624 | 3.3069 | 42,997 | no gain over kernel 3 |
| `fractal` (shared-block hierarchy) | 62,848 | 3.6603 | 61,786 | 2.5s, weak |
| `local-noattn` (history 3 + conv 5, no attention) | 161,092 | 3.0021 | 36,540 | 4.2s |
| `local-noattn-mlp` (history 3, no attention/conv) | 159,040 | 3.0038 | 51,736 | 3.0s |
| `local-lru-hist3` (LRU + history 3) | 151,360 | 3.1959 | 20,757 | 7.4s |
| `local-gla-hist3` (GLA + history 3) | 184,128 | 3.1742 | 8,516 | 18.0s |

Observations:

- Even the existing non-transformers beat or match plain GPT at tuned LR.
  `fsm-la` is a strong 0.21M-parameter model, but it is 3-6x slower on CPU than
  the local MLP. NCA is striking: **50k params** (4x smaller than GPT) reaches
  3.22 BPC with Adam and **2.76** with Muon, in 3-4s.
- Local history embeddings help recurrent models too: LRU improves from 3.470
  to 3.196 and GLA from 3.400 to 3.174, but they remain slower and weaker than
  the local MLP at this budget.
- Local history helps every family: LRU improves from 3.470 to 3.196, GLA
  from 3.400 to 3.174, NCA from 3.217 to 3.172 (AdamW) and 3.101 with
  distillation, and the Transformer from 3.509 to 2.986. The attention-free
  MLP is the extreme case: its blocks do no token mixing at all, so every bit of
  context comes from the history embeddings, and it still wins because it avoids
  attention's cost.

## Why the no-attention MLP works here

`local-noattn-mlp` is:

```text
x_t = wte(tok_t) + wpe(t) + sum_{k=1..3} prev_embed[k](tok_{t-k})
x   = MLP_block_1(x) -> ... -> MLP_block_4(x)
logits_t = lm_head(ln_f(x_t))
```

There is no token mixing inside the blocks at all. With history 3, the model is
a neural 4-gram with position-dependent MLP feature mixing. On a 150-step,
100k-token budget, local character statistics are most of what the data can
teach; attention has not had time to learn much long-range structure. Adding
the n-gram teacher gives the model a strong local distribution to distill.

The causal depthwise conv branch (`local-noattn`) did not improve test BPC over
the pure MLP (2.5255 vs 2.5255 with Muon on seed 1337), so the extra conv cost
is unnecessary here.

## Caveats

- **Tiny budget.** 260 stories, 150 steps, context 128, char vocab 69. The
  result is about this regime, not about transformers in general.
- **No long-range test.** The no-attention MLP cannot see more than three
  previous tokens (apart from its position embedding), so it will fail tasks
  that require copying, induction, long-range recall, or state tracking. Use
  `src.probes` and longer-context/longer-training comparisons before drawing
  broader conclusions.
- **No inference benchmark.** The research harness measures training only.
  KV-cache/state differences at sampling time are not evaluated here.
- **Parameter matching.** The local MLP has 159k params vs 212k GPT; the
  comparison is not parameter-matched in the no-attn rows (it uses fewer
  params and less compute). NCA rows deliberately show the small-parameter
  advantage.
- **Vocab scaling.** History embedding tables grow with vocabulary. For BPE
  (8-16k vocab), use hashed local-context embeddings, shared history
  projections, or a causal conv/SSM branch instead of per-token history tables.
- **Seed coverage.** Most existing-model and local-variant rows in the broad
  table are one seed. The final transformer/no-attention comparison and the
  two NCA Muon rows are three seeds. Recheck small deltas before treating them
  as real.

## Next experiments

1. **Where does attention start winning?** Run the no-attn local MLP vs
   local-hist3 transformer at 500-2000 steps, context 256/512, and 2,000
   stories. Add copy/induction/bracket probes to check the expected long-range
   deficit.
2. **Hybrid local + long-range.** Keep the cheap no-attn MLP for most layers
   and insert one lightweight recurrent/linear-attention or attention layer
   (e.g., FSM-LA or GLA) every few blocks. This could recover long-range ability
   at a fraction of full attention cost.
3. **NCA with local context.** NCA reached 2.67 BPC with 64k params; try
   learned kernels, more iterations with per-step embeddings, and local history
   with hashed projections. It is the most parameter-efficient model in this
   screen.
4. **Prior-guided sparse compute.** Use n-gram entropy to skip blocks for easy
   tokens in the local MLP; cheap local compute + conditional long-range layer.
5. **BPE/byte-patch non-transformers.** Re-test the local MLP and NCA with
   hashed local history and the conv branch on BPE/bytes, where vocabulary is
   much larger and history tables need compression.
6. **Learning-rate schedules.** Tune warmup/decay and Muon NS steps for the
   no-attention models; this sprint used constant LRs.

## Reproduction

```bash
# existing non-transformers + local no-attention screen (seed 1337)
PYTHONPATH=. uv run python scripts/research_cheaper.py \
  --variants gpt adam-1e3 local-hist3 fsm-la-adam1e3 lru-adam1e3 \
    gla-adam1e3 nca-adam1e3 nca8-adam1e3 nca-k5-adam1e3 \
    fractal-adam1e3 local-noattn local-noattn-mlp \
    local-lru-hist3 local-gla-hist3 \
  --seeds 1337 --stories 260 --steps 150 --eval-every 50 \
  --batch 8 --eval-batches 5 --test-stories 100 --threads 4

# final three-seed transformer vs non-transformer comparison
PYTHONPATH=. uv run python scripts/research_cheaper.py \
  --variants gpt adam-1e3 local-hist3 \
    muon-nest-lr01-local-hist3 \
    muon-nest-lr01-local-hist3-distill-b1 \
    muon-local-noattn-mlp muon-distill-local-noattn-mlp \
    muon-distill-noattn-mlp-hist5 muon-nca muon-distill-nca-hist3 \
  --seeds 1337 1338 1339 --stories 260 --steps 150 --eval-every 50 \
  --batch 8 --eval-batches 5 --test-stories 100 --threads 4
```

Pipeline examples:

```bash
# attention-free local MLP
uv run python -m src.pipeline \
  --arch local --local-mode bigram --local-history 3 --local-no-attention \
  --optimizer muon --muon-lr 0.01 --muon-nesterov --learning-rate 1e-3 \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/local_noattn_muon.pt

# recurrent SSM with local history
uv run python -m src.pipeline \
  --arch local-ssm --local-ssm-kind gla --local-history 3 \
  --learning-rate 1e-3 --stories 2000 --steps 2000 --eval-every 250 \
  --batch 16 --out checkpoints/local_gla_hist3.pt

# NCA with local history
uv run python -m src.pipeline \
  --arch nca --nca-history 3 --optimizer muon --muon-lr 0.01 \
  --muon-nesterov --learning-rate 1e-3 --stories 2000 --steps 2000 \
  --eval-every 250 --batch 16 --out checkpoints/nca_hist3.pt
```

Reports: `reports/research_20261216-*.json` and `.md`.
