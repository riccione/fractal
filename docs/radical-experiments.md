# Radical experiments: beyond transformers and beyond backprop

Status: implementation scaffolding complete; training results pending.

The first-wave models, the non-neural baseline, and the capability probes are
implemented. No training experiments have been run for them yet. The second-wave
moonshots (backprop-free training, Titans-lite test-time memory, JEPA) remain
design-only.

The previous plan treated attention as an engineering problem. This one takes
the opposite stance: the transformer is optional, backprop is optional, and
next-token prediction is optional. The goal is not to beat GPT-3. It is to use
this tiny, fast repo as a screening lab for inductive biases that might matter
later.

## Implementation status

| Experiment | Module | Architecture / command | Status |
| --- | --- | --- | --- |
| E0 compression / n-gram baseline | `src/compress.py` | `python -m src.compress` | implemented |
| E0b stronger reservoir | `src/vsa.py` | `--arch vsa` | implemented |
| E1 pure recurrent / SSM | `src/ssm.py` | `--arch lru`, `--arch gla` | LRU + GLA implemented; DeltaNet pending |
| E1b local recurrent / SSM | `src/local_ssm.py` | `--arch local-ssm` | implemented |
| E2 masked diffusion LM | `src/diffusion.py` | `--arch mdlm` | implemented |
| E3 recursive depth | `src/recursive.py` | `--arch recursive` | implemented |
| E3b low-rank weights | `src/lowrank.py` | `--arch lowrank` | implemented |
| E3c mixture-of-depths | `src/mod.py` | `--arch mod` | implemented |
| E3d local context features | `src/local_gpt.py` | `--arch local` | implemented |
| E3e value residuals | `src/value_residual.py` | `--arch value-residual` | implemented |
| E3f Muon optimizer | `src/optim.py` | `--optimizer muon` | implemented |
| E4 fractal / multi-scale hierarchy | `src/fractal.py` | `--arch fractal` | two-level causal hierarchy implemented |
| E5 multi-scale VSA | `src/vsa.py` | `--arch vsa` | implemented |
| E6 neural cellular automaton | `src/nca.py` | `--arch nca` | implemented |
| capability probes | `src/probes.py` | `python -m src.probes --checkpoint ...` | implemented |
| E7 backprop-free | — | — | design only |
| E8 Titans-lite test-time memory | — | — | design only |
| E9 JEPA / latent prediction | — | — | design only |

The smoke test:

```bash
uv run python scripts/smoke_models.py
uv run python scripts/verify_radical.py
```

The cheaper-and-smarter and non-transformer training screens are in
[`docs/cheaper-smarter-research.md`](cheaper-smarter-research.md) and
[`docs/non-transformer-research.md`](non-transformer-research.md).

The first builds every architecture, runs one forward/backward pass, decodes
three tokens, and round-trips a checkpoint. The second checks chunkwise SSM
logits against recurrent decoding, VSA scan against a sequential recurrence,
fractal/NCA causality, and diffusion generation across a context boundary.
Neither is a training run.

## Why this repo is a good radical lab

- 0.2M parameters, char-level vocab, 1.5M training characters, CPU only.
- A full 2,000-step run takes minutes, so dozens of ideas can be falsified in a
  day.
- `src/compare.py` already provides matched data, tokenizer, steps, seeds,
  evaluation, and throughput reporting.
- The existing GPT and FSM baselines are honest controls. A radical result only
  means something relative to them.
- The repo already contains a linear-attention surrogate (`fsm-la`) and a
  fixed reservoir (`fsm-r`), so the non-transformer direction is not starting
  from zero.

Small scale is for screening, not for proving scaling laws. A negative result
here means "this inductive bias did not help on 1.5M characters", not "this
idea cannot work".

## Five axes of radicality

| Axis | Question | Examples | Keeps transformer? | Keeps backprop? |
| --- | --- | --- | --- | --- |
| 1. Mixer | Replace attention only | linear attention, SSM, long convolution, VSA, CA | yes | yes |
| 2. Block/stack | Replace the transformer block | RNN, SSM, CNN, CA, recursive depth, VSA | no | yes |
| 3. Training | Replace backprop | predictive coding, forward-forward, target prop, ES, Hebbian, reservoir readout | any | no |
| 4. Objective | Replace next-token prediction | masked diffusion, JEPA, latent prediction, multi-token, concept-level | any | yes/no |
| 5. Representation | Replace tokens/granularity | bytes, patches, concepts, programs, graphs | any | any |

Most "post-transformer" work only moves along axis 1 or 2. The more radical
experiments move along 3, 4, or 5. A useful program should include at least one
of each.

## The fractal hypothesis: five operationalizations

The word "fractal" is currently a metaphor. It can be made testable in at least
five distinct ways:

| Operationalization | Self-similarity | Minimal implementation | Hypothesis |
| --- | --- | --- | --- |
| Recursive depth | same block repeated | loop one block K times with deep supervision | test-time compute substitutes for parameters |
| Multi-scale / RG hierarchy | same mixer at several resolutions | pool, apply shared block, upsample with residuals | hierarchy improves BPC per FLOP and long-range structure |
| Cellular automata | same local rule everywhere | 1D conv + MLP, iterate K steps, gated update | local iteration builds global context |
| Multi-scale associative memory | same binding operator at all scales | phasors/permutation, bundle, decay, cleanup, readout | holographic memory is enough |
| Recursive generative model | same generative module recursively | block-level autoregression, recurse over blocks | divide-and-conquer beats flat autoregression |

These are genuinely different architectures. Running all five at the same
parameter budget would be a novel "Fractal Bench", even if several lose.

## Cheap control experiments first

### E0 - Non-neural compression baseline

**Axis:** representation / training.

**Hypothesis:** a large part of char-level TinyStories is local statistics. A
strong context-mixing or PPM model may come surprisingly close to the 0.2M
transformer.

**Implementation:** order-k Markov with Kneser-Ney/backoff, PPM, or a small
online context-mixing model (logistic mixing of order-k predictions trained by
SGD). Pure Python/NumPy, no torch. Evaluate with the same held-out split.

**Why it matters:** if a compression model matches GPT, the transformer is
mostly a very expensive n-gram model at this scale. If it is far worse, there
is real learned structure to chase. This is the cheapest and most informative
control in the entire agenda.

**Kill criterion:** none; it is a baseline. Report BPC, model size, and
encode/decode speed.

### E0b - Stronger reservoir readout

**Axis:** training / fractal memory.

**Hypothesis:** the current `fsm-r` result (5.2 BPC) is a floor, not a ceiling.
A nonlinear readout, multiple random projections, and a better multi-scale
memory may close part of the gap without backprop through the core.

**Implementation:** keep fixed phasor/permutation features; add
ridge regression, a small MLP readout, or a Hebbian/online readout. Try
hierarchical binding (char -> word -> sentence).

**Why it matters:** it tests the "holographic" claim directly and is very fast.

## Tier 1 - high-information, feasible experiments

### E1 - Pure recurrent / state-space model

**Axis:** block/stack.

**Hypothesis:** a diagonal LRU, GLA, or DeltaNet can match GPT at 0.2M on short
context and beat it on long context and decode speed.

**Implementation:** `src/ssm.py`; 4 layers, 64d, gated MLP. The current LRU is
a real diagonal decay; the GLA variant uses input-dependent per-channel decay.
Both train with a chunkwise scan and decode with a recurrent state. A delta-rule
variant (DeltaNet) is still pending.

**Expected:** competitive BPC, likely slightly worse on exact recall; DeltaNet
should beat additive GLA, which should beat LRU. Long-context throughput should
be much better.

**Kill criterion:** more than 0.3 BPC worse than GPT with no speed or
long-context advantage.

### E2 - Masked diffusion language model

**Axis:** objective.

**Hypothesis:** non-autoregressive training can approach AR BPC at small scale
and enables parallel generation and infilling.

**Implementation:** `src/diffusion.py`, selected with `--arch mdlm`. It masks a
random fraction of characters and predicts the clean ones (a masked-diffusion
objective), then samples by iterative unmasking. The existing training loop
passes the shifted next-token tensor as `targets`, but the model uses `idx` as
the clean sequence and ignores `targets`. Its loss/BPC is a masked-token proxy,
not autoregressive next-token BPC, so compare it as a separate objective.

**Expected:** worse BPC at tiny scale, but much faster parallel generation and
a unique infilling capability. The interesting question is how much BPC is
lost per unit of decode speed.

**Kill criterion:** incoherent samples and no speed/infilling advantage after a
fixed budget. A negative result is still useful.

### E3 - Recursive-depth / TRM-style tiny network

**Axis:** fractal (recursive depth).

**Hypothesis:** iterative weight-shared computation improves sample efficiency
and structured reasoning at fixed parameter count.

**Implementation:** one or two blocks applied K times, with deep supervision at
each iteration and an optional halting head. Compare K=1, 2, 4, 8 at matched
parameters. Train on next-token prediction first; add copy/induction/bracket
probes.

**Expected:** modest BPC gains, possibly better on structured probes; too much
recursion may hurt. The TRM result suggests small recursive networks can punch
above their weight on some tasks.

**Kill criterion:** no gain at any K and unstable training.

### E4 - Fractal generative / renormalization-group hierarchy

**Axis:** fractal (multi-scale and recursive generative).

**Hypothesis:** hierarchical block modeling captures story structure better per
FLOP than flat autoregression.

**Implementation:** `src/fractal.py`. The current model is a two-level causal
hierarchy: local transformer mixing inside fixed chunks, a causal pass over
chunk summaries, and a feedback of the previous summary into the next chunk,
all using the same shared block. A full recursive generative decomposition is
future work.

**Expected:** competitive or better BPC per FLOP; harder to train; genuinely
novel for text. The MIT Fractal Generative Models work is the image-domain
precedent.

**Kill criterion:** worse BPC and no FLOP or long-range advantage.

### E5 - Multi-scale VSA / hyperdimensional memory

**Axis:** fractal (associative memory) + non-backprop readout.

**Hypothesis:** a multi-scale holographic memory with a small learned readout
can capture local and global structure; the current reservoir is a weak
instantiation, not a refutation.

**Implementation:** encode char and position as phasors or bipolar
hypervectors; bind with circular convolution or permutation; bundle with
multiple decay scales; train a linear/MLP readout, or use ridge regression.
Add a cleanup memory and hierarchical binding.

**Expected:** weak BPC but very fast and interpretable; a rigorous test of the
"fractal synaptic matrix" idea. A positive surprise would be valuable.

**Kill criterion:** much worse BPC with no speed or interpretability advantage.

## Tier 2 - moonshots

### E6 - Neural cellular automaton language model

**Axis:** block/stack + fractal (local rules).

**Hypothesis:** strictly local, weight-shared, iterated updates can build global
context. TextNCA is the recent precedent.

**Implementation:** per-position state; shared local rule (1D conv + MLP);
K iterations with gated in-place updates; readout predicts the next character.
Optionally add hierarchical local attention at multiple scales.

**Expected:** likely worse BPC at 0.2M, but interesting if iteration depth
learns to propagate information. The "edge of chaos" framing is a useful
diagnostic.

**Kill criterion:** no improvement with iteration depth and much worse BPC.

### E7 - Backprop-free training

**Axis:** training.

**Hypothesis:** local learning (predictive coding, forward-forward, target
propagation, equilibrium propagation) can train a small LM to within a modest
BPC gap of backprop.

**Implementation:** start with a small MLP over a fixed context window, then an
RNN. Predictive coding: run a relaxation phase, update weights from local
prediction errors. Forward-forward: positive/negative data and local goodness.
Compare wall-clock, memory, and BPC against a backprop control of identical
size.

**Expected:** worse and less stable; recent work reports negative results at
scale, and PC-ALM is still a research release. The value is a clean, documented
negative or a surprising small-scale win.

**Kill criterion:** divergence or >0.5 BPC worse after three seeds. Report it
anyway.

### E8 - Titans-lite: test-time memory

**Axis:** training/inference.

**Hypothesis:** a small neural memory updated at test time (by surprise/gradient
descent) improves long-context modeling and sample efficiency.

**Implementation:** an MLP memory with an associative key-value loss; surprise
from the gradient; momentum and adaptive forgetting; read/write around a local
attention or linear core. Train the outer parameters normally; update the
memory weights at inference.

**Expected:** hard to train; may show no gain at tiny scale. But it is one of
the most conceptually different directions in current research.

**Kill criterion:** unstable memory or no long-context gain.

### E9 - JEPA / latent prediction

**Axis:** objective.

**Hypothesis:** predicting embeddings of future spans instead of tokens yields
better representations and sample efficiency.

**Implementation:** context encoder, EMA target encoder, predictor; JEPA loss
on masked spans, optionally plus next-token CE. Use a small transformer or SSM
backbone.

**Expected:** modest gains or collapse at tiny scale; needs care with
EMA/collapse prevention. LLM-JEPA and VL-JEPA are the current precedents.

**Kill criterion:** representation collapse or worse BPC with no linear-probe
gain.

## Wildcards

These are genuinely unproven or expensive. Keep them as stretch goals, not
commitments:

- **Spiking neural networks** trained with surrogate gradients; event-driven,
  sparse, hardware-friendly. Likely weak at 0.2M, but biologically interesting.
- **Oscillatory / phase-based networks**; holographic binding with complex
  phases, perhaps closer to the original FSM paper.
- **Grammar induction / neurosymbolic parsing**; learn a probabilistic grammar
  or rewrite system. TinyStories has simple syntax, so this is less absurd than
  it sounds.
- **Program synthesis**; learn a program that generates the corpus. Very hard,
  but the ultimate compression test.
- **Modern Hopfield / energy-based retrieval**; attention is already a Hopfield
  update, so the radical version is energy minimization with sparse patterns.
- **Neural ODE / deep equilibrium** sequence models; continuous depth and
  implicit fixed points.
- **Evolutionary / genetic search** over weights or architectures; no gradients
  at all. Expensive on CPU, but a small reservoir/readout is feasible.
- **Quantum, thermodynamic, optical, or morphological computing**; not
  practical in this repo, but worth naming if the goal is to think beyond
  digital backprop.

## Evaluation protocol

A radical experiment needs a fair comparison:

1. **Matched parameters** and, where possible, matched training tokens/FLOPs.
2. **Primary metric:** held-out test BPC on the existing TinyStories split.
3. **Secondary metrics:** train/inference/decode tok/s, peak memory, checkpoint
   size, seed variance.
4. **Capability probes** beyond BPC:
   - copy/repeat a random sequence,
   - induction (A B ... A -> B),
   - bracket/parenthesis matching,
   - entity tracking across a short story,
   - long-context retrieval.
5. **Sample efficiency:** BPC vs tokens, not just final BPC.
6. **Qualitative behavior:** does the model learn interpretable n-grams,
   grammar rules, CA dynamics, or VSA bindings?
7. **Three seeds**; report mean ± std.
8. **Negative-results log:** what failed, at what budget, and why. This repo
   already values honest reporting; keep that.

"Interesting" does not have to mean better BPC. A method that is 0.2 BPC worse
but 10x faster, or trains without backprop, or generalizes OOD, is still a
result.

## Recommended first wave

Start with the cheapest experiments that test different axes:

| Order | Experiment | Axis | Why first | Command |
| ---: | --- | --- | --- | --- |
| 1 | E0 compression/n-gram baseline | representation | establishes how much is local statistics | `uv run python -m src.compress --order 4` |
| 2 | E1 LRU/GLA | block/stack | tests "no transformer" with backprop | `uv run python -m src.compare --variants lru gla --seeds 1337` |
| 3 | E2 masked diffusion LM | objective | tests "no next-token prediction" | `uv run python -m src.compare --variants mdlm --seeds 1337` |
| 4 | E3 recursive-depth | fractal/depth | tests test-time compute vs parameters | `uv run python -m src.compare --variants recursive --seeds 1337` |
| 5 | E4 fractal hierarchy | fractal/multi-scale | the most original fractal idea | `uv run python -m src.compare --variants fractal --seeds 1337` |
| 6 | E5 multi-scale VSA | fractal/memory | rigorous test of the holographic claim | `uv run python -m src.compare --variants vsa --seeds 1337` |
| 7 | E6 causal NCA | block/stack + local rules | tests local iterated computation | `uv run python -m src.compare --variants nca --seeds 1337` |

Single-run examples:

```bash
uv run python -m src.pipeline --arch lru \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/lru.pt

uv run python -m src.pipeline --arch mdlm \
  --stories 2000 --steps 2000 --eval-every 250 --batch 16 \
  --out checkpoints/mdlm.pt

uv run python -m src.evaluate --checkpoint checkpoints/lru.pt --test-stories 500
uv run python -m src.bench --checkpoint checkpoints/lru.pt --mode train
uv run python -m src.probes --checkpoint checkpoints/lru.pt
```

If E1 or E2 looks promising, scale it on the existing GPU infrastructure. If
E4 or E5 produces any positive signal, that is the most distinctive result for
this repo.

Keep E7 (backprop-free) and E8 (test-time memory) as second-wave moonshots.
They are high-risk and need custom training loops, but they are the most
radical.

## Repo integration

- `src/ssm.py`: diagonal LRU and input-gated GLA with chunkwise training and
  recurrent decoding.
- `src/diffusion.py`: masked diffusion denoiser, integrated as
  `--arch mdlm`. It uses `idx` as the clean sequence and ignores the shifted
  `targets` tensor, so the existing training loop works. Its loss is a
  masked-token proxy, not autoregressive next-token BPC.
- `src/recursive.py`: weight-shared recursive-depth transformer with optional
  deep supervision.
- `src/fractal.py`: two-level causal hierarchy with a shared transformer block.
- `src/vsa.py`: fixed multi-scale complex phasor memory with a trained
  linear/MLP readout.
- `src/nca.py`: causal, weight-shared 1D cellular-automaton model.
- `src/compress.py`: interpolated n-gram baseline.
- `src/probes.py`: copy, induction, bracket, and entity probes.
- `scripts/smoke_models.py`: builds and round-trips every architecture without
  training.
- `scripts/verify_radical.py`: checks chunkwise vs recurrent SSM logits, VSA
  scan vs recurrence, fractal/NCA causality, and diffusion generation.
- `docs/negative-results.md`: log every failed run with budget and
  configuration.
- Keep GPT and FSM-LA as controls in every comparison. A radical result without
  a control is not a result.

`build_model`, `pipeline.py`, `bench.py`, and `compare.py` recognize the new
architectures. `evaluate.py` and `probes.py` load their checkpoints through the
same `build_model` path. The diffusion model fits the existing
`forward(idx, targets) -> logits, loss` contract, so it does not need a separate
training loop; its generation is a chunked iterative denoiser.

## Epistemic hygiene

- At 0.2M parameters and 1.5M characters, almost everything is underdetermined.
  Do not conclude "architecture X does not work"; conclude "X did not work in
  this budget".
- Match tokens and FLOPs, not just steps. A slow method that sees fewer tokens
  is not fairly compared.
- Some methods need their own tricks (diffusion samplers, PC relaxation, ES
  populations, JEPA anti-collapse). Implement the standard recipe before
  declaring failure.
- TinyStories is simple and repetitive. A method that wins here may be exploiting
  local statistics. Use the probes and an OOD split.
- Negative results are valid results. The point of the exercise is to learn
  which inductive biases survive contact with data.
