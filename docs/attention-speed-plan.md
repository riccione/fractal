# Attention speed plan: exact kernels, subquadratic mixers, and the fractal path

Status: implemented for the exact SDPA path, chunkwise FSM attention, reservoir
scan, KV/state caches, hybrid stack, and parity harness. The quality and
long-context experiments are recorded in the README.

## Bottom line

There is no single replacement that makes this model dramatically faster at the
current context length. At `block_size=128`, quadratic attention is only about
20% of a training step, so removing the `T^2` term alone buys little. Two
different goals need two different answers:

1. **Exact speed, zero quality change.** Replace the hand-written attention
   with PyTorch SDPA (the fused CPU FlashAttention kernel) and add a KV cache
   for decoding. This changes no math and is the correct first step. Measured
   on this machine: **1.26x** training at context 128, **3.65x** at 1024,
   **4.68x** at 2048; decode **1.4-2x** faster for GPT.
2. **True subquadratic, quality preserved by construction.** The FSM
   ("fractal") mixer is already a decayed linear attention / state-space model,
   but `src/fsm.py` currently evaluates it in quadratic form. Rewriting it in
   chunkwise-parallel form is **mathematically equivalent** (verified to fp32
   rounding) and gives **2.1x** at context 512, **2.6x** at 1024, **3.7x** at
   2048, plus **O(1) per-token decode** (measured 3.4x faster than the current
   recompute path). This is the strongest subquadratic option that does not
   trade quality for speed.

For quality/speed at larger scale, use a **hybrid stack**: a few exact SDPA
layers interleaved with FSM/linear layers. This is the industry-standard
approach and should be validated against GPT with the existing BPC harness.

Approximate methods (windowed/local attention, Performer/Nyström/Linformer,
GLA/DeltaNet) can work, but they are new model classes and must be trained from
scratch and validated. Distillation from a softmax teacher is the fallback if a
subquadratic student loses too much BPC.

## What the code does today

| Location | Current behavior | Cost |
| --- | --- | --- |
| `src/pipeline.py:84-118` | `CausalSelfAttention`: `q @ k^T`, explicit mask, softmax, `@ v` | O(T^2 d) time, O(T^2) memory |
| `src/fsm.py:84-157` | `MultiScaleSynapticAttention`: four explicit decay matrices and a `(B,H,S,T,T)` weight tensor | O(S T^2 d) time, O(S T^2) memory |
| `src/fsm.py:295-308` | `FSMReservoir._features`: explicit `(S,T,T)` decay matrices | O(S T^2 F) time |
| `src/pipeline.py:199-212`, `src/fsm.py:237-250` | `generate` recomputes the full context for every token | O(T^2) work per generated token |

A profiler run with 8 CPU threads on the default 4L/4H/64d model:

| context | attention-related share of step | dominant cost |
| ---: | ---: | --- |
| 128 | ~20% | MLP, linear projections, LayerNorm, per-op overhead |
| 512 | ~55% | attention (`bmm`, `mul`, `softmax`, mask) |
| 1024 | ~70% | attention |

That is why subquadratic attention only pays off once context grows. At 128,
the MLP and framework overhead dominate.

## Measured options

Indicative numbers from this machine (8 CPU threads, PyTorch 2.15.0+cpu,
FP32, random weights). Absolute throughput varies with load; the ratios are the
useful signal.

### Exact kernel: SDPA

`F.scaled_dot_product_attention(..., is_causal=True)` selects the fused CPU
FlashAttention backend (confirmed with `SDPBackend.FLASH_ATTENTION`). On a
trained checkpoint the logits match the hand-written path to **8.6e-6 max
absolute difference** (mean magnitude 3.7), i.e. pure fp32 rounding.

| context | batch | manual tok/s | SDPA tok/s | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 16 | 22,922 | 28,945 | 1.26x |
| 256 | 8 | 10,555 | 16,737 | 1.59x |
| 512 | 4 | 6,084 | 10,972 | 1.80x |
| 1024 | 2 | 3,297 | 12,034 | 3.65x |
| 2048 | 1 | 2,642 | 12,368 | 4.68x |

This is a constant-factor and memory win, not an asymptotic one. It is the
cheapest change with guaranteed quality parity.

### Subquadratic rewrite: FSM chunkwise / recurrent

The FSM formula is

```text
S_t^k = gamma_k S_{t-1}^k + v_t k_t^T
z_t^k = gamma_k z_{t-1}^k + k_t
o_t   = sum_k alpha_k (q_t S_t^k) / (q_t z_t^k + eps)
```

The current code computes the same result by materializing the four
`gamma^(t-s)` matrices. The chunkwise form processes `C` tokens at a time:
intra-chunk attention plus a small running state per scale. A prototype matches
the current quadratic output to **3.6e-7 max absolute difference** and
gradients to fp32 tolerance.

| context | quadratic tok/s | chunkwise tok/s | speedup |
| ---: | ---: | ---: | ---: |
| 128 | 11,579 | 7,807 | 0.67x (slower) |
| 256 | 6,416 | 6,948 | 1.08x |
| 512 | 3,020 | 6,300 | 2.09x |
| 1024 | 1,419 | 3,637 | 2.56x |
| 2048 | 476 | 1,778 | 3.73x |

At 128, the chunkwise implementation loses to the quadratic one because the
per-chunk Python loop and many small matmuls dominate. The plan is therefore to
dispatch on context: quadratic for short sequences, chunkwise for long ones.
The asymptotic gain grows with `T`; at 1024+ the quadratic path is also
memory-heavy (`(B,H,S,T,T)` tensors).

### Decode

Current generation recomputes the full context per token.

| model | current | cached/recurrent | speedup |
| --- | ---: | ---: | ---: |
| GPT, context 128 | 371 tok/s | 519 tok/s | ~1.4x |
| FSM-LA, context 128 | 108 tok/s | 371 tok/s | ~3.4x |

The FSM recurrent step is exact for total length <= `block_size`. Beyond that,
absolute learned position embeddings prevent a naive cache from being exact;
see the risks section.

### Local/window attention warning

A sliding-window mask passed to SDPA on CPU was **slower** than full causal
attention (0.73-0.95x at 128-1024) because the CPU kernel does not exploit mask
sparsity. Local/global attention needs a block-sparse implementation to be
worth it, so it is not a first-line option for this CPU target.

## Candidate approaches

| Approach | Training | Decode | Exact? | CPU fit | Quality risk | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| SDPA / fused FlashAttention | O(T^2), much lower constant, no T^2 buffer | O(T^2) | yes | excellent | none | do first |
| KV cache / recurrent state | unchanged | O(T) or O(1) per token | yes (within context) | good | none | do with SDPA |
| FSM multi-scale linear, chunkwise | O(T C d + T d^2) | O(1) | yes, equals current FSM | good at T>=512 | none vs current FSM | do second |
| Hybrid SDPA + FSM layers | between | cached + state | new model | good | empirical | main quality/speed bet |
| Local window + global tokens | O(T w) | O(T w) | no | poor via masks; needs block-sparse | moderate | later, long context |
| Block-sparse / NSA | O(T sqrt(T)) or O(T) | O(T) | no | custom kernels | moderate | research |
| Performer / Nyström / Linformer | O(T m d) | O(m d) | no | implementable | recall loss, tuning | backup |
| GLA / DeltaNet / Mamba-2 / RetNet | O(T) | O(1) | no | Triton/GPU; CPU chunkwise possible but slow | low with gating/delta | later, at scale |
| Distillation from softmax teacher | teacher + student | student | no | good | none if it matches | fallback |

### Notes

- **SDPA** is the only option that is simultaneously exact, fast, and a
  one-line change. It should be the new default for GPT. Keep the manual path
  behind a flag for parity checks and CPU fallback.
- **FSM chunkwise** is not an approximation. It is the same multi-scale decayed
  linear attention written in the standard parallel form. It also makes the
  model's true complexity clear: linear in `T` once chunked, constant-state at
  inference.
- **Hybrid** is the most likely way to match softmax quality at scale. Start
  with 1 exact layer : 1 linear layer and 1 : 3, kept at the same parameter
  budget. The repo already shows the FSM mixer (mathematically linear attention)
  beating GPT on BPC at this scale (2.126 vs 2.657), so the linear mixer is not
  obviously weaker here.
- **Local/sparse** attention is attractive for long contexts but needs a real
  block-sparse kernel. Masks in SDPA do not give the speedup on CPU.
- **Performer/Nyström/Linformer** are simple to prototype but have a history of
  recall degradation on language modeling; they are backups, not the first
  choice.
- **GLA/DeltaNet** add input-dependent gating or the delta rule and are the
  strongest modern linear-attention family, but the mature implementations are
  Triton/GPU-oriented. The FSM's multi-scale decay already captures the
  RetNet-like part of that idea.
- **Distillation** is the safety net: train a strong softmax teacher, then
  train a linear/hybrid student with a KL term. It preserves quality better
  than training the student from scratch, at the cost of a two-stage pipeline.

## Can this be used with transformers and with the fractal approach?

**Transformers.** Yes. SDPA is a drop-in replacement for the manual attention
in `CausalSelfAttention`. Beyond that, a transformer block can host either a
softmax mixer or a linear/FSM mixer, so a hybrid stack is a small change to
`Block`/`build_model`, not a new training pipeline. KV caching is the standard
transformer decode optimization and is exact within the context window.

**Fractal.** Yes, and the fractal path benefits more:

- `FSM` is a decayed linear attention over multiple scales. The chunkwise
  algorithm applies directly; the per-scale normalization must be kept
  (normalize each scale, then mix with `softmax(scale_logits)`).
- The same state recurrence gives an O(1) decode step: keep `S` and `z` per
  layer, head, and scale.
- `FSMReservoir` can also be scanned: its fixed phasor features are
  `state_t = gamma state_{t-1} + bound_t`, which removes the explicit
  `(S,T,T)` matrices and makes the reservoir linear-time at long context.
- The multi-scale decay is a natural fit for a **hybrid**: keep a few exact
  SDPA layers for precise recall and use FSM layers for cheap long-range
  mixing. This is the "fractal + transformer" combination worth testing.
- A genuinely new fractal direction (not required for the first pass) is a
  hierarchical/local scheme with log-spaced windows or a tree of block sizes,
  giving O(T log T) mixing with exact local attention. That is research, not a
  drop-in.

## Recommended plan

### Phase 0 - parity harness and measurements

- Add `attn: str = "manual"` to `Config` in `src/pipeline.py`; add
  `--attn {manual,sdpa}` to `pipeline.py`, `bench.py`, and `compare.py`.
- Add `scripts/verify_attention.py`:
  - load `checkpoints/compare/gpt_s1337.pt`, run manual and SDPA on the same
    batch, assert max logit diff < 1e-4;
  - run the FSM quadratic and chunkwise paths on the same random input, assert
    max output diff < 1e-5;
  - compare recurrent FSM decode with the full forward for
    `prompt + generated <= block_size`.
- Record baseline reports at contexts 128, 256, 512, 1024, 2048 with
  `src.bench`.

### Phase 1 - exact wins

- Make SDPA the default GPT attention. Use
  `dropout_p=self.dropout if self.training else 0.0, is_causal=True`; remove the
  stored mask from the SDPA path.
- Add a KV cache to `GPT.generate`. For sequences within `block_size` it is
  exact. For longer sequences, re-prefill the last `block_size` tokens when the
  window slides (cheap and exact for the current absolute-position model), or
  switch to RoPE/ALiBi later.
- Implement `MultiScaleSynapticAttention` chunkwise and recurrent paths behind
  `--fsm-attn {quadratic,chunkwise}` and `--fsm-chunk C`. Dispatch to quadratic
  for short contexts until the chunkwise kernel is tuned.
- Replace `FSMReservoir`'s explicit decay matrices with a prefix/scan form.
- Acceptance: exact-path BPC delta < 0.001; SDPA >= 1.2x at 128, >= 3x at
  1024; FSM chunkwise >= 2x vs quadratic at 1024; FSM decode >= 3x.

### Phase 2 - quality experiments

Add variants to `src/compare.py`:

| Variant | Mixer |
| --- | --- |
| `gpt-sdpa` | GPT + SDPA (control) |
| `fsm-la-chunk` | FSM + chunkwise (exact control) |
| `gpt-hybrid-1-1` | alternating SDPA and FSM layers |
| `gpt-hybrid-1-3` | 1 SDPA layer per 3 FSM layers |
| `gpt-local-global` | optional, only with a block-sparse kernel |

Run 2,000 steps, 3 seeds, same data/optimizer/eval as the existing comparison.
Report test BPC, train/inference/decode tok/s, parameter count, and checkpoint
size. Decision rule: pick the fastest variant within +0.05 BPC of the best, or
any variant that improves BPC at lower cost.

### Phase 3 - long context and scale

- Repeat the comparison at `block_size` 512 and 1024. Note that `join_stories`
  already concatenates stories, so longer blocks cross story boundaries; this
  is acceptable for a throughput experiment but should be stated.
- Measure peak memory as well as throughput. The quadratic FSM path allocates
  `(B,H,S,T,T)` tensors and will not survive large contexts.
- If unbounded generation matters, replace learned absolute positions with
  RoPE or ALiBi so the KV cache/recurrent state is exact beyond `block_size`.
- If the hybrid still trails softmax quality, try GLA/DeltaNet-style gating or
  move to Phase 4.

### Phase 4 - distillation fallback

- Train the best softmax or hybrid teacher.
- Distill into a fully linear/hybrid student with
  `CE + beta * KL(teacher || student)` on logits; optionally match attention
  maps in the exact layers.
- This is only needed if Phase 2's linear student loses more than the accepted
  BPC margin.

## Risks and open questions

- **Short-context ceiling.** At context 128, no attention replacement will give
  a large training speedup. If the immediate goal is just faster 128-token
  training, ship SDPA and stop; do not expect 10x from a linear mixer.
- **Position embeddings.** The current model uses learned absolute positions.
  A KV cache or FSM recurrent state is exact only while the sequence fits in
  `block_size`. For longer generation, either re-prefill on window slides or
  switch to relative positions.
- **Chunkwise overhead.** On CPU, many small matmuls can lose to a single large
  quadratic matmul at short context. Tune `C` (start at 64) and dispatch by
  context length.
- **Quality evidence.** The exact rewrites are quality-neutral by construction.
  Hybrid/approximate variants need the 3-seed BPC comparison; do not assume the
  existing FSM-LA win transfers to a hybrid without measuring.
- **Scale.** This repo is 0.2M parameters on a 1.5M-character slice. Linear
  attention's quality advantage/disadvantage is scale-dependent; treat these
  results as a harness for the decision, not evidence at 1B parameters.
- **Backend.** `torch>=2.15` is required for the CPU SDPA FlashAttention
  backend. Keep the manual path as a fallback and for parity tests.

## Appendix - raw method

- Hardware: 8 CPU threads, PyTorch 2.15.0+cpu, FP32, no GPU.
- Models: default `4L/4H/64d`, vocab 79, unless noted.
- Training numbers: forward+backward over random batches, 5 warmup steps, 10-20
  timed steps; tokens/s = `batch * block_size * iters / elapsed`.
- SDPA parity: loaded `checkpoints/compare/gpt_s1337.pt`, compared logits on
  the same 8x128 random batch.
- Chunkwise parity: random input, compared attention outputs and gradients
  against `MultiScaleSynapticAttention.forward` for chunk sizes 16-256.
- Decode: 17-token prompt, 100 generated tokens, 3 warmup runs, single timed
  run; numbers are indicative.
