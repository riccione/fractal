# Byte Latent Transformer and compute-optimal tokenization

Status: fixed-patch BLT-lite implemented; entropy patching and full BLT pending.

Implemented: `--tokenizer byte`, `--arch byte-patch`, fixed byte patches, mean
patch embeddings, a global transformer, a parallel next-patch byte head, BPB
evaluation, and byte-tokenizer support in pipeline/evaluate/bench/compare.
Not implemented: entropy patching, local encoder/decoder cross-attention, and
hash n-gram byte embeddings.

## The claim, and what the papers actually show

**Tokenization is a compute hyperparameter.** The compression rate

```text
T = average bytes of text per token
```

changes how many transformer positions are needed to consume a byte of text.
BPE on English is around `T ≈ 4.57`; SuperBPE around `T ≈ 6.16`;
character/byte tokenization is around `T ≈ 1`.

The 2026 *Compute Optimal Tokenization* study (Limisiewicz et al., FAIR at
Meta, arXiv 2605.01188) trains 988 BLT models from 50M to 7B parameters and
finds:

- The compute-optimal data-to-model ratio is roughly constant in **bytes per
  parameter**, not tokens per parameter. The optimal value is around
  `ρ = B / N ≈ 60` bytes/parameter.
- For every compute budget there is an optimal compression rate `T*`.
  Loss is U-shaped in `T`: too little compression wastes compute, too much
  compression loses information.
- `T*` decreases slowly with compute. Their latent-tokenized fit gives
  `T* = T0 / C^δ` with `T0 ≈ 18.2`, `δ ≈ 0.035`: about `T* = 3.69` at
  `C = 1e20` FLOPs and `T* = 3.33` at `2e21` FLOPs.
- The trend holds for subword tokenizers too, not only BLT. BPE is not
  universally optimal; its compression is a point on the curve.
- The effective compute relation is `C ≈ 6 N B / T`, where `B` is bytes and
  `B/T` is the number of tokens.

**BLT** (Pagnoni et al., arXiv 2412.09871) is the architecture that makes `T`
controllable:

- UTF-8 bytes, no fixed patch vocabulary.
- A small **patcher** transformer predicts next-byte entropy.
- A new patch starts when the entropy exceeds a threshold; high-entropy spans
  get short patches, predictable spans get long patches.
- A **local encoder** aggregates byte embeddings into patch representations,
  optionally with hash n-gram embeddings.
- A **global transformer** runs once per patch.
- A **local decoder** cross-attends back to byte representations and predicts
  the next byte.
- Result: matches BPE at 8B/4T bytes, with better inference efficiency and
  robustness; patch sizes are dynamic, not a fixed vocabulary.

The radical implication is right: the tokenizer is not neutral. A fixed
compression rate chosen for a large model may be wrong for a small one, and a
model that allocates more compute to hard spans can beat a fixed tokenizer at
the same FLOPs.

## Why this repo is a difficult but useful testbed

Current repo facts:

- 0.2M-parameter GPT, 128-position context, CPU.
- 1.5M training characters / bytes in the default slice.
- BPE 4,096 on this slice gives about **4.17 bytes/token**.
- Character tokenization is `T ≈ 1`.
- The TST/bag experiments added a different data unit, but not a compression
  sweep.

The data budget is the key problem. At `ρ = 60` bytes/parameter, a 0.2M model
would want about **12M training bytes**. The default slice has 1.5M. The repo
is **data-limited**, not compute-limited. The compute-optimal tokenization
paper is fit on 50M–7B models and 5e18–2e21 FLOPs; extrapolating `T*` down to
0.2M/1.5MB is far outside the validated range.

Implication: we should not spend weeks reproducing full BLT at 0.2M and expect
the paper's scaling result. The useful experiment is a **compression sweep**
that asks a smaller question:

> At this scale and data budget, does a different bytes-per-position rate
> improve time-to-target bits-per-byte at matched compute?

## Two implementation levels

### 1. BLT-lite: byte/patch transformer

A cheaper architecture that preserves the key variable, bytes per position:

- Input: UTF-8 bytes, vocabulary 256.
- Patch construction:
  - fixed-size patches `T ∈ {2, 4, 6, 8, 12}`;
  - optional entropy patches from a small byte patcher or a cheap n-gram
    entropy proxy.
- Patch encoder: mean of byte embeddings in the patch, plus a patch-position
  embedding. Optional small local encoder (conv or cross-attention).
- Global transformer: the existing GPT/FSM block stack, but over patch
  positions.
- Local decoder: for patch `i`, predict the bytes of patch `i+1` from the
  global hidden state `h_i`. Two stages:
  1. parallel byte head: `h_i` + byte position → logits for each byte in the
     next patch;
  2. causal local decoder: a small transformer over the target patch,
     conditioned on `h_i`, predicting bytes left-to-right.
- Loss: next-byte cross-entropy, reported as **bits per byte (BPB)**.
- Optional hash n-gram byte embeddings for local encoder/decoder.

This tests whether compression `T` and patch-level compute allocation help at
our scale, without the full BLT training recipe.

### 2. Full BLT

Add:

- a trained entropy patcher (small transformer, next-byte entropy);
- local encoder/decoder cross-attention;
- hash n-gram embeddings;
- dynamic variable-length patches with masks;
- byte-level KV/cache generation.

This is a larger project. It is only worth doing if BLT-lite shows a
compression signal.

## Cheap high-compression baselines first

Before BLT-lite, add two cheaper ways to move `T`:

- `--tokenizer word`: whitespace/punctuation tokens. Likely `T ≈ 5–7` on
  TinyStories.
- BPE vocabulary/composition sweeps:
  - current BPE saturates around `T ≈ 4.2` on this slice;
  - a larger data slice or a SuperBPE-style multi-word merge can reach
    `T ≈ 6`;
  - vocabulary masking / smaller vocab lowers `T`.

These are much cheaper than BLT and directly test the claim that `T` is a
compute knob. If a word/SuperBPE baseline at `T ≈ 6` beats BPE at `T ≈ 4.2`
at matched compute, that is already a useful result. If it does not, BLT is
unlikely to rescue the idea at this scale.

## Metrics

Use **BPB** as the primary metric, because it is tokenizer-independent:

```text
BPB = total next-byte loss / (ln 2 * number of bytes)
```

For ASCII TinyStories, BPB is close to BPC, but BPB is the right unit for
compression experiments.

Track:

- BPB at a fixed compute budget;
- time-to-target-BPB;
- bytes per model parameter `ρ`;
- bytes per transformer position `T`;
- patch-size distribution and boundary rate;
- FLOPs per byte (global + local + patcher);
- model parameters, checkpoint size, wall-clock.

BPC can remain as a secondary metric for char/BPE compatibility.

## Experiment plan

### Phase 0 — byte tokenizer and fixed patches

- Add `--tokenizer byte` (UTF-8 bytes, 256 IDs).
- Add `--data-unit patches` with fixed `--patch-size`.
- Add `--patch-mode fixed` and BPB reporting.
- Add tests for byte round-trip, patch windows, and loss.

### Phase 1 — BLT-lite with fixed patches

- Patch encoder = mean byte embeddings + patch position.
- Global transformer over patches.
- Parallel byte head for the next patch.
- Sweep `T = 2, 4, 6, 8, 12` plus BPE (`T ≈ 4.2`) and word tokens if
  available.
- Use the **30MB data suite** (20k stories) to reduce the data-limited
  confound; the default 1.5MB slice is too small.
- Match compute per byte, not steps. A larger `T` means fewer positions per
  byte, so compare at matched bytes/FLOPs.

### Phase 2 — entropy patching

- Train a small byte-level patcher (2 layers, 64d) on the training bytes.
- Boundary when next-byte entropy > threshold; cap max patch length.
- Alternatively start with a cheap n-gram entropy proxy from
  `src.compress.py`.
- Compare fixed vs entropy patches at the same average `T`.
- Record patch-size distribution.

### Phase 3 — local decoder

- Replace the parallel byte head with a small causal decoder conditioned on
  the global patch hidden state.
- Compare quality and FLOPs; the parallel head is cheaper but not a true BLT
  decoder.

### Phase 4 — compute-optimal sweep

- Model sizes: 0.05M, 0.2M, 0.5M (or as large as CPU allows).
- Compression: `T = 1, 2, 4, 6, 8, 12`.
- Data: 30MB suite; bytes/parameter near 60 where possible.
- For each compute budget, fit or inspect BPB vs `T` and locate `T*`.
- Compare with the paper's trend: does `T*` move with scale/compute?
- Keep BPE and char as controls; report negative results.

## Implementation sketch

New modules:

```text
src/byte_tokenizer.py   UTF-8 byte tokenizer and patch batches
src/patch_model.py      BLT-lite local encoder/global/decoder
src/patcher.py          entropy patching (optional)
```

Or add to `src/bags.py`/`src/tokenizer.py` if the code stays small.

CLI:

```text
--tokenizer byte
--data-unit patches
--patch-size T
--patch-mode fixed|entropy
--patch-threshold H
--patch-max-length N
--local-decoder parallel|causal
--target-bpb VALUE
```

Evaluation:

- `evaluate.py` adds `bits_per_byte`, `bytes_per_char`, `tokens_per_byte`.
- `compare.py` accepts the compression flags and reports `T`, BPB, target
  time, and bytes/parameter.

Model compatibility:

- Byte/patch support is a new model family, not a type of tokenizer inside the
  existing GPT. Reuse `TransformerBlock` for the global transformer and a
  small `TransformerBlock`/MLP for local modules.
- Start with GPT-style global blocks; do not mix with FSM/SSM until the byte
  path is stable.

## Risks and open questions

- **Data-limited regime.** 1.5M bytes is far below `ρ ≈ 60` for 0.2M
  parameters. Use the 30MB slice, or conclusions will be dominated by
  overfitting and epochs, not compression.
- **Tiny scale.** The paper's `T*` fit is outside our compute range.
  Extrapolating `T* ≈ 8` at `1e10` FLOPs is suggestive, not evidence.
- **Full BLT is expensive.** Patcher, local encoder/decoder, cross-attention,
  hash n-grams, dynamic masks, and byte generation are substantial.
- **BLT-lite is not BLT.** Mean-pooled patches and a parallel byte head remove
  the cross-attention and local autoregression that make BLT work. Treat it as
  a compression probe, not a reproduction.
- **Entropy patching has known failure modes.** Recent 2026 work argues that
  entropy boundaries can miss computed values and that boundary dependence
  matters. A learned boundary predictor or a different patching rule may be
  needed.
- **Byte models are longer.** At context 128 bytes, the text window is four
  times shorter than BPE at 128 tokens. Patch positions restore the effective
  window, but dynamic patches and masks complicate caching.
- **Positional encodings.** This repo uses learned absolute positions; BLT
  uses RoPE. A byte/patch model may need RoPE/ALiBi.
- **Inference.** Full BLT generation is byte-level and needs a decoder cache;
  it will not reuse the existing token-level generation path.

## Recommendation

Do **not** replace BPE with full BLT now. The evidence says tokenization is a
compute hyperparameter, but this repo is data-limited and six orders of
magnitude below the paper's compute range.

Do this instead:

1. Add `--tokenizer byte` and a **fixed-patch BLT-lite** probe.
2. Add BPB metrics and `--target-bpb`.
3. Run a compression sweep `T = 2, 4, 6, 8, 12` vs BPE on the **30MB**
   data suite, matched by bytes/FLOPs.
4. Add a cheap word/SuperBPE-style high-compression baseline before full BLT.
5. Only if a compression signal appears, implement entropy patching and the
   causal local decoder.

The most likely outcome at 0.2M is a negative or flat result. That is still
useful: it tells us whether the tokenizer-as-compute-hyperparameter idea has
any foothold below the paper's validated scale.
