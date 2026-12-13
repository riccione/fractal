# Mixture-of-Recursions implementation plan

Status: MoR-lite implemented; token-choice routing and KV caching pending.

Implemented: shared transformer stack, expert-choice per-sequence top-k routing,
capacity schedule, hierarchical filtering, gated residual updates, compaction,
pipeline/bench/compare integration, and routing tests. Not implemented:
token-choice routing, recursion-wise KV caching, depth-wise inference batching.

## What MoR is

Mixture-of-Recursions (MoR, arXiv 2507.10524, NeurIPS 2025) combines two
efficiency ideas inside one recursive transformer:

1. **Parameter sharing.** A shared stack of transformer blocks is applied for
   several recursion steps instead of using a separate block per layer.
2. **Adaptive token depth.** A lightweight router decides how many recursion
   steps each token needs. Easy/predictable tokens exit early; harder tokens
   continue deeper.

Reported results at 135M–1.7B scale:

- **19% faster training**
- **25% lower peak memory**
- **25% fewer FLOPs at equal data**
- Competitive quality with about **50% fewer parameters at equal compute**
- At equal training FLOPs, lower validation loss and better few-shot accuracy
  than vanilla and fixed-depth recursive transformers

The core claim: **not all tokens need the same amount of thinking.**

## Two routing strategies

### Expert-choice

At each recursion step `r`, a router scores every currently active token:

```text
g_t^r = activation(theta_r^T H_t^r)
```

The top-k tokens continue through the shared block; the rest keep their
current hidden state. Only tokens selected at step `r` can be re-evaluated at
`r+1` (hierarchical filtering). The update is gated:

```text
H_t^{r+1} = g_t^r * f(H_t^r, Phi) + H_t^r   if selected
H_t^{r+1} = H_t^r                            otherwise
```

To match a balanced token-choice budget with `N_r` recursions, the capacity
fractions are:

```text
N_r=2: 1,     1/2
N_r=3: 1,     2/3, 1/3
N_r=4: 1,     3/4, 1/2, 1/4
```

This gives perfect compute allocation but can leak future information during
training because the top-k threshold is computed over the whole sequence. The
paper uses an auxiliary router or regularization to mitigate this.

### Token-choice

A single router at the start assigns each token a fixed depth `i in 1..N_r`.
Each token takes exactly `i` recursion steps. It is causal, but load balancing
is harder and usually needs a balancing loss or a loss-free routing algorithm.
Token-choice underperformed expert-choice in the paper (40.0% vs 42.6% average
few-shot at `N_r=3`).

## KV caching strategies

- **Recursion-wise caching:** cache only tokens active at each recursion depth.
  Attention is restricted to those tokens. This cuts attention FLOPs to about
  `(k/N_ctx)^2` per layer and KV memory/IO to roughly `(N_r+1)/(2N_r)`.
- **Recursive sharing:** cache the first recursion's KV pairs and reuse them at
  all depths. This saves more memory (`1/N_r`) but attention FLOPs only drop to
  `k/N_ctx`.

Training can use recursion-wise attention without a persistent KV cache. MoR's
inference speedup comes from depth-wise batching and only caching active
tokens.

## Why this is interesting for our repo

The repo already has a fixed-depth recursive model:

- `RecursiveGPT` applies a small stack of blocks for `n_recursions` passes with
  deep supervision.
- `MoR` would add a router that decides per-token depth, making the recursion
  adaptive instead of fixed.

At 0.2M parameters and 128 context, the potential wins are:

- fewer block applications per batch;
- shorter attention sequences at deeper recursions;
- smaller activations and peak memory;
- lower parameter count by sharing blocks.

But there are obvious risks at this scale:

- the router and compaction overhead can dominate tiny matmuls on CPU;
- shared blocks reduce capacity;
- the paper's gains are measured at 135M–1.7B, not 0.2M;
- expert-choice leakage may matter in a tiny model;
- attention among only active tokens changes the model semantics.

This is a good falsification experiment, not a guaranteed win.

## Proposed implementation: MoR-lite

### Configuration

```text
--arch mor
--mor-n-layer 2          # unique shared blocks
--mor-recursions 2       # N_r
--mor-router expert|token
--mor-capacity 1.0,0.5   # optional explicit schedule
--mor-kv recursion|share # training attention choice
--mor-aux-loss 0.01      # router/load-balance auxiliary loss
```

The first version should use **expert-choice** routing because:

- the gate `g_t^r` gives a differentiable path for selected tokens;
- it matches the paper's best result;
- capacity is fixed per sequence, so no load-balancing loss is needed for the
  active-set size.

Token-choice can be added afterward.

### Forward pass

```text
1. Embed tokens and add positions once.
2. active = all positions.
3. for r in range(N_r):
     scores = router[r](x[active])                  # per active token
     k = ceil(T * capacity[r])
     idx = top-k indices per sequence (sorted by position)
     selected = active[idx]
     z = x[selected]                                # (B, k, D)
     delta = shared_blocks(z)                       # causal among selected
     x[selected] = x[selected] + gate[idx] * delta
     active = selected                              # hierarchical filtering
4. Final layer norm + LM head on the full sequence.
5. Standard next-token cross-entropy on all positions.
```

Important details:

- `top-k` must be per sequence, not across the whole batch, to keep batch
  boundaries and causality manageable.
- Sort selected indices by original position before running the shared blocks.
- Attention at depth `r` is causal among the selected tokens only
  (recursion-wise caching).
- Apply the gate to the block delta: `x + g * block(x)`. This is the closest
  stable residual form for our existing blocks.
- Tokens not selected at a depth keep their hidden state unchanged.
- At `r=0`, capacity 1.0 means every token is processed once. Deeper
  recursions shrink the active set.

### Compute counting

Track and report:

- active tokens per recursion;
- total token-block applications;
- estimated FLOPs relative to GPT and fixed-recursive;
- attention sequence lengths per recursion;
- average selected depth and router utilisation.

For `N_r=2` and capacities `[1, 1/2]`, block applications are `1.5T` instead
of `2T` for a fixed two-recursion model: a 25% reduction. For `N_r=3` with
`[1, 2/3, 1/3]`, it is `2T` instead of `3T`: a 33% reduction.

### Router training

- Expert-choice: score `s = Linear(D,1)(x_active)`, gate `sigmoid(s)`.
  Selected tokens get gradients through the gate and block. The top-k
  selection itself is discrete.
- Add a small auxiliary router loss if routing collapses: for example,
  encourage gate values to correlate with per-token loss or keep utilisation
  near the capacity. Start with 0 and only add if the router collapses.
- Token-choice later: use a Gumbel-softmax/straight-through depth router and a
  balancing loss.

### KV and generation

- Training: no persistent cache; recursion-wise attention on compacted active
  sets.
- Generation: first version recomputes the full forward pass per token, reusing
  the existing `generate` loop. This preserves correctness but not the paper's
  inference throughput.
- Second version: add recursion-wise KV caching and depth-wise batching. This is
  a separate, larger piece of work.

## Repo integration

New module `src/mor.py`:

```text
MoRConfig
MoR
  shared_blocks
  routers[r]
  embed_tokens / forward_embeddings
  forward(idx, targets)
  generate()
```

Reuse `TransformerBlock`, `causal_lm_loss`, `count_parameters`, and
`sample_next_token` from `src/nn_utils.py`.

Add to:

- `src/pipeline.py`: `--arch mor`, config construction, CLI flags.
- `src/bench.py`: architecture-only config and checkpoint path.
- `src/compare.py`: `mor-2`, `mor-3` variants.
- `src/evaluate.py`: works automatically through `build_model`.
- `scripts/smoke_models.py` / `scripts/verify_radical.py`: shape, routing,
  and capacity tests.

Possible variant names:

```text
mor-2        2 unique blocks, 2 recursions
mor-3        2 unique blocks, 3 recursions
mor-4        2 unique blocks, 4 recursions
mor-token-3  token-choice variant
```

## Tests

1. **Shape and loss**: tiny batch forward/backward, logits shape, finite loss.
2. **Capacity**: for `N_r=2`, 100% of tokens active at depth 0 and 50% at
   depth 1; selected indices are a subset of previous active indices.
3. **No cross-batch mixing**: routing and compaction stay within each sequence.
4. **Causality of the shared block**: selected tokens attend only to earlier
   selected tokens.
5. **Determinism**: same seed produces the same routing path.
6. **Checkpoint round-trip**: save/load, evaluate, generate.
7. **Compute count**: active token totals match the capacity schedule.

## Experiment plan

Start small and matched.

### Controls

- GPT 4L/4H/64d (0.213M)
- Fixed recursive 2 blocks × 4 recursions (existing `recursive`, ~0.114M)
- MoR 2 blocks × 2 recursions (`mor-2`)
- MoR 2 blocks × 3 recursions (`mor-3`)
- MoR 4 blocks × 2 recursions (`mor-4-4`, if parameter-matched comparison is
  needed)

### Data

- First pass: 260 stories / ~0.2M training chars for a quick signal.
- Second pass: 2,000 stories / 1.5M train chars, 3 seeds, 2,000 steps.
- Match steps and, separately, match estimated FLOPs.
- Report test BPC, val loss, wall-clock, peak memory, active depth, and
  parameter count.

### Metrics

- Test BPC / perplexity.
- Time-to-target-BPC.
- Train and inference tok/s.
- Peak memory (`resource.getrusage` or torch profiler).
- Average recursion depth and router utilisation.
- Simulated FLOPs from active token counts.

### What would count as a win

- Same or better BPC at lower wall-clock or FLOPs.
- Same BPC with fewer parameters at matched compute.
- Lower peak memory at matched quality.
- A routing pattern that visibly correlates with token difficulty.

A negative result at 0.2M is plausible and useful.

## Risks and open questions

- **Tiny scale.** The paper starts at 135M. At 0.2M, shared blocks and routing
  overhead may dominate.
- **Compaction overhead on CPU.** Gathering/scattering active tokens is not
  free; the theoretical FLOP reduction may not translate into wall-clock gains.
- **Expert-choice leakage.** Top-k over the sequence is non-causal. The paper
  uses auxiliary routing; our first version may need an auxiliary loss or may
  simply tolerate it at small scale.
- **Token-choice balancing.** A top-1 depth router needs straight-through
  gradients and a balancing loss; it is a second-phase feature.
- **Attention semantics.** Restricting attention to active tokens changes what
  the model can see at deeper recursions. Recursive KV sharing is an
  alternative but changes the compute/quality tradeoff.
- **Learned absolute positions.** Our GPT uses learned position embeddings;
  MoR uses the same positions across recursion steps. This should be fine, but
  a no-position/RoPE ablation may be useful.
- **Data-limited regime.** As with TST and BLT, 0.2M parameters on 1.5M bytes is
  far from compute-optimal. Gains may only appear on the 30MB suite or with
  more tokens.
- **Generation.** The first implementation will not get the paper's inference
  speedup; it needs recursion-wise KV caching and depth-wise batching.

## Recommendation

Implement **MoR-lite with expert-choice routing** first:

1. Shared 2-block stack, 2 and 3 recursions, capacities `[1, 1/2]` and
   `[1, 2/3, 1/3]`.
2. Per-sequence top-k compaction, recursion-wise causal attention, gated
   residual updates.
3. Track active token counts and approximate FLOPs.
4. Compare against GPT and fixed-recursive on a small subset, then the full
   2,000-story slice.
5. Add token-choice routing and KV caching only if the training signal is
   promising.

The first question is not “can MoR beat GPT at 0.2M?” It is “does adaptive
recursion save enough compute to matter without losing too much quality?” If
the answer is no at this scale, that is a clean, documented result.
