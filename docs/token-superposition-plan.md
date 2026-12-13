# Token Superposition Training plan

Status: core implementation complete; experiments pending.

Implemented: `unicode` tokenizer alias, bag batches, mean-CE/multi-hot bag
loss, TST/recovery phase switching, target-BPC gating, GPT/FSM/hybrid/SSM/
recursive/fractal/NCA bag support, compare reporting, and remote-matrix flags.
Deferred: VSA/FSM-R/MDLM bags and a literal word tokenizer.

This plan adds three user-facing options:

1. `--tokenizer unicode` — one token per Unicode character (the current
   character-level tokenizer under a clearer name).
2. `--tokenizer bpe` — byte-level BPE (already implemented).
3. `--data-unit bags` — train on bags of contiguous base tokens using Token
   Superposition Training (TST), then recover with standard next-token training.

TST is tokenizer-agnostic: a bag can contain Unicode characters or BPE tokens.
"Bags of words" in the literal whitespace-word sense is a possible extra
tokenizer, but the faithful TST experiment is bags of base tokens.

## What TST actually does

From Nous Research, *Efficient Pre-Training with Token Superposition*
(arXiv 2605.06546, 2026):

- Take a token sequence of length `L = l * s` and split it into `l`
  non-overlapping bags of `s` contiguous tokens.
- Input side: replace each bag by the **mean** of its `s` token embeddings.
  The transformer processes `l` bag positions, not `L` token positions.
- Output side: at bag position `k`, predict the **next bag** of `s` tokens.
  The multi-hot cross-entropy is equivalent to the mean of `s` ordinary CE
  terms:

  ```text
  MCE(logits, target_bag) = (1/s) * sum_i CE(logits, target_bag[i])
  ```

  This means no new head, no dense multi-hot matrix, and no new kernel. We can
  implement it with `s` ordinary `cross_entropy` calls or one flattened CE.
- Phase 1: superposition for a fraction `r` of training steps (paper: 0.2–0.4).
- Phase 2: standard next-token training for the remaining `1-r`. The inference
  model is unchanged. There is a temporary loss spike at the switch.
- Two hyperparameters: bag size `s` and superposition ratio `r`. Paper finds
  `s ≈ 3–8` at 270M and `s = 16` at 10B; `r ∈ [0.2, 0.4]` is robust.
- Optional refinement: weight target position `i` by `1/i` for `s ≥ 8`.
  We should support uniform first, power-law as an option.

This is a training-loop change only. The architecture, tokenizer, optimizer,
and checkpoint format can remain identical.

## Current repo fit

- `src/tokenizer.py` already has `CharTokenizer` (Unicode code points) and
  `BPETokenizer`.
- `get_batch()` in `src/pipeline.py` produces token windows and shifted targets.
- Models embed token IDs internally. TST needs to (a) embed a bag by averaging
  token embeddings and (b) run the rest of the model from those embeddings.
- `--target-bpc` and `compare.py` already measure time-to-target-BPC after
  recovery; we need to gate target checks to the recovery phase.
- `src/evaluate.py` should keep evaluating the recovered model normally.

## Design decisions

### Bag construction

- Non-overlapping bags of size `s`, matching the paper.
- For `l` bag positions, sample `(l + 1) * s` base tokens:
  - input bags: positions `0 .. l-1`
  - target bags: positions `1 .. l`
- `l` is the model's `block_size` during the bag phase. The underlying text
  window is `(l + 1) * s` base tokens. This is the paper's "s× more text per
  forward pass at the same number of transformer positions."
- Recovery phase returns to `block_size` base-token positions.
- No within-bag position information. Do not add token-position embeddings
  before averaging; the paper reports that this hurts.

### Input embedding

Add a model method:

```python
def embed_bags(self, bags: Tensor) -> Tensor:
    # bags: (B, l, s)
    # return (B, l, D)
```

For transformer-family models:

```python
x = self.wte(bags).mean(dim=2)
if self.wpe is not None:
    x = x + self.wpe(torch.arange(l))
return x
```

For SSM (`lru`/`gla`) there is no `wpe`; return the mean only.
No change to the transformer body.

### Body/head interface

Add a second method to supported models:

```python
def forward_embeddings(self, x: Tensor) -> Tensor:
    # x: (B, l, D) -> logits (B, l, V)
```

Refactor each model's `forward` into:

```python
def forward(self, idx, targets=None):
    x = self.embed_tokens(idx)
    logits = self.forward_embeddings(x)
    ...
```

This is a small, mechanical refactor. It also makes future data-unit changes
easier.

Initial support:

| Model | Bag support |
| --- | --- |
| `gpt` | yes |
| `fsm-la` | yes |
| `gpt-hybrid` | yes |
| `lru`, `gla` | yes (no position embeddings) |
| `recursive` | yes; bag loss currently uses the final logits (deep-supervision bag loss is a follow-up) |
| `fractal` | yes |
| `nca` | yes |
| `vsa`, `fsm-r` | defer; features are not a plain `wte` lookup |
| `mdlm` | not applicable; reject `--data-unit bags` |

### Loss

Add `src/bags.py`:

```python
@dataclass
class BagBatch:
    inputs: Tensor   # (B, l, s)
    targets: Tensor  # (B, l, s)

def make_bag_batch(data, batch, positions, bag_size, generator) -> BagBatch: ...
def bag_mce_loss(logits, targets, weighting="uniform") -> Tensor: ...
def estimate_bag_loss(model, batches) -> float: ...
```

`bag_mce_loss`:

```python
losses = [
    F.cross_entropy(logits.reshape(-1, V), targets[:, :, i].reshape(-1))
    for i in range(s)
]
return torch.stack(losses).mean()
```

Optional power-law weighting:

```python
weights = torch.tensor([1.0 / (i + 1) for i in range(s)])
return (torch.stack(losses) * weights).sum() / weights.sum()
```

This avoids materializing a dense `(B, l, s, V)` tensor.

### Training schedule

New CLI options:

```text
--data-unit tokens|bags        default: tokens
--bag-size S                   default: 4
--bag-ratio R                  default: 0.3 (superposition fraction)
--bag-weight uniform|power     default: uniform
--bag-min-recovery-steps N     optional safety floor
```

Phase schedule:

```text
tst_steps = round(steps * bag_ratio)
phase = "bags" if step < tst_steps else "tokens"
```

- Phase 1 uses `make_bag_batch` and `bag_mce_loss`.
- Phase 2 uses the existing `get_batch` and next-token CE.
- Continue the same optimizer state. Do not reset the model.
- If `bag_ratio = 1.0`, warn that the checkpoint is not a usable next-token
  model and disable final sampling/target-BPC.
- If `bag_ratio = 0.0`, it is exactly standard training (control).

### Logging and metrics

During the bag phase:

- `bag_loss` (MCE, mean CE per base token)
- `bag_bpc = bag_loss / ln(2) * tokens_per_char`
- `text_tokens_seen`: base tokens consumed, including target bags
- `model_tokens_seen`: bag positions processed

During recovery:

- existing token loss, `val_bpc`, `val_perplexity`
- `target_bpc` is checked **only** in the recovery phase
- target step/time/tokens in checkpoints and `compare.py`

Do not treat token BPC during the bag phase as a valid model-quality metric.
The model is not a next-token model until recovery.

### Checkpoints

The underlying model config is unchanged. Add training metadata only:

```json
{
  "bag_size": 4,
  "bag_ratio": 0.3,
  "bag_weight": "uniform",
  "tst_steps": 600,
  "recovery_steps": 1400,
  "phase": "tokens",
  "text_tokens_seen": 12345678
}
```

`evaluate.py` and `bench.py` continue to load the standard model and
tokenizer. No bag-specific inference path is needed after recovery.

### Comparison and infra

`src/compare.py`:

- add `--data-unit`, `--bag-size`, `--bag-ratio`, `--bag-weight`
- pass them to `src.pipeline`
- record them in settings
- target search must only consider history records with `phase == "tokens"`
- report bag settings and `text_tokens` consumed

`infra`:

- pass the same four options through `run_remote.sh`, `run_experiment.sh`,
  and `run_matrix.sh`
- record them in `manifest.txt`

### Tokenizer option 1

Add `unicode` as an alias for the current character tokenizer:

```text
--tokenizer char|unicode|bpe
```

Internally `char` and `unicode` can both build `CharTokenizer`. Keep the stored
kind as `"char"` for old checkpoint compatibility, or store `"unicode"` for new
runs and accept both on load. The simpler choice is to keep `"char"` internally
and treat `unicode` as a CLI alias.

### Literal word bags (optional follow-up)

If you want bags of whitespace words rather than bags of base tokens:

- add `--tokenizer word`, using a deterministic regex such as
  `r"\w+|[^\w\s]"` plus a whitespace token;
- build the word vocabulary from the training stories;
- use the same `--data-unit bags` code, with word IDs instead of char/BPE IDs.

This is a separate tokenizer, not required for faithful TST. It can be added
after the base bag implementation.

## Implementation phases

### Phase 0 — tokenizer naming

- Add `unicode` alias to `--tokenizer`.
- Update docs and help text.
- No checkpoint format change.

### Phase 1 — bag data and loss

- Add `src/bags.py` with `BagBatch`, `make_bag_batch`, `bag_mce_loss`,
  `estimate_bag_loss`.
- Unit-check MCE against a dense multi-hot BCE for a tiny case.
- Check that bag batches never cross the sampled window boundary and that
  `(l+1)*s` tokens are consumed per sample.

### Phase 2 — GPT bags

- Refactor `GPT` into `embed_tokens`, `embed_bags`, `forward_embeddings`.
- Add `--data-unit bags`, `--bag-size`, `--bag-ratio`, `--bag-weight`.
- Implement the phase switch in `pipeline.py`.
- Verify:
  - bag forward/backward works;
  - phase switch from bags to tokens works;
  - `bag_ratio=0` reproduces standard training;
  - `bag_ratio=1` warns about no recovery;
  - checkpoint saves/loads and evaluates after recovery.

### Phase 3 — other architectures

- Add `embed_bags` / `forward_embeddings` to FSM, hybrid, LRU/GLA, recursive,
  fractal, NCA.
- Reuse the same bag loss. The recursive model currently applies it to the
  final logits only; a configurable per-recursion bag loss is a follow-up.
- Reject bags for VSA/FSM-R/MDLM initially with a clear error.

### Phase 4 — comparison and infra

- Add compare flags and target gating.
- Pass flags through the remote matrix runner.
- Add bag metadata to manifests and reports.

### Phase 5 — experiments

Start with the GPT baseline, then FSM/hybrid if bag training is stable.

Suggested first matrix:

| Axis | Values |
| --- | --- |
| tokenizer | `unicode`, `bpe` |
| data unit | `tokens`, `bags` |
| bag size | 2, 4, 8 |
| bag ratio | 0.2, 0.3, 0.4 |
| recovery | remaining steps |
| target BPC | e.g. 2.0, 1.8 |

Compare:

- final test BPC after recovery;
- time-to-target-BPC (including both phases);
- total text tokens consumed;
- bag MCE and token BPC curves;
- sample quality after recovery.

Use matched steps/FLOPs and matched final-BPC views, not just tok/s. Report
negative results; TST is unproven at 0.2M scale.

## Risks and open questions

- **Tiny scale.** The paper validates 270M–10B. At 0.2M the optimal `s` may be
  small (2–4) or the method may not help. That is a valid experiment.
- **Learned absolute positions.** The paper uses RoPE and leaves it unchanged.
  Our GPT uses learned absolute position embeddings. Bag phase trains positions
  `0..l-1`; recovery trains `0..block_size-1`. This mismatch is a real risk.
  Consider a `--no-pos-emb` or RoPE/ALiBi ablation if recovery is unstable.
- **Effective context.** With `l = block_size` bag positions and bag size `s`,
  phase 1 sees `(l+1)*s` base tokens. At `block_size=128`, `s=4` that is 516
  tokens; `s=8` is 1,032. Attention/state memory grows accordingly.
- **Bag-phase BPC is invalid.** Only the recovered model is a next-token model.
  Target-BPC must be gated to recovery.
- **BPE vs Unicode bag semantics.** A bag of 4 BPE tokens covers more text than
  a bag of 4 Unicode characters. Report `tokens_per_char` and chars per bag.
- **Data-bound regime.** TST consumes more text per step. If the corpus is the
  constraint rather than compute, it can be counterproductive. Our slice is
  small; measure text tokens consumed.
- **Dense multi-hot is unnecessary.** Use mean-CE/MCE as in the paper; it is
  cheaper and matches the recovery objective better.
- **No architecture change.** Do not add a separate bag head or change the
  checkpoint architecture; the post-recovery model must remain identical.
