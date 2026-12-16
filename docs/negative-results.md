# Negative results log

A failed experiment is only useful if the budget and configuration are recorded.
Add a row for every run that was abandoned or that lost clearly, including
negative results that were expected.

| date | experiment | config / command | budget | result | interpretation |
| --- | --- | --- | --- | --- | --- |
| 2026-12-13 | `lowrank-r32/r16/r8`, `recursive-1x4` | `src.compare --variants lowrank-r32 lowrank-r16 lowrank-r8 recursive-1x4` | 150 steps, 260 stories, ctx 128, 1 seed | BPC 3.865 / 3.869 / 3.939 and 3.946 vs GPT 4L 3.825 | Naive low-rank and aggressive fixed recursion are dominated by a shallower dense model at 0.2M; see `docs/efficiency-probes.md`. Low-rank still needs Spectron/Muon and large GEMMs. |
| 2026-12-16 | value residuals (`value-residual`, `value-shared`) | `scripts/research_cheaper.py --variants value-res value-shared` | 150 steps, 260 stories, 1 seed | BPC 3.846 / 3.848 vs GPT 3.847 (AdamW 1e-3: 3.510 vs 3.509) | No quality gain at 0.2M from first-layer value fusion or shared values; see `docs/cheaper-smarter-research.md`. |
| 2026-12-16 | EMA 0.95 / 0.99 | `scripts/research_cheaper.py --variants gpt-ema95 gpt-ema99` | 150 steps, 260 stories, 1 seed | BPC 3.930 / 4.407 vs GPT 3.847 | EMA lags the fast-moving iterate at 150 steps; not a free win at this budget. |
| 2026-12-16 | n-gram prior as additive logits / annealed curriculum | `scripts/research_cheaper.py --variants prior-fixed prior-anneal prior-recover` | 150 steps, 260 stories, 1 seed | n-gram alone 1.973; fixed hybrid 2.010; anneal pure 4.084 vs AdamW 1e-3 3.509 | Strong teacher, but additive prior does not beat the prior alone and annealing hurts the pure transformer; soft-target distillation is the useful form. |
| 2026-12-16 | local history > 3 | `scripts/research_cheaper.py --variants local-hist4 local-hist5` | 150 steps, 260 stories, 1 seed | BPC 3.031 / 2.989 vs hist3 2.986 (AdamW 1e-3); Muon 2.512 / 2.523 vs hist3 2.488 | Three previous-token embeddings is the sweet spot at this budget. |
| YYYY-MM-DD | e.g. `lru` | `src.compare --variants lru --seeds 1337` | 2,000 steps, ctx 128 | test BPC X vs GPT Y | e.g. no gain at short context |

Guidelines:

- Report mean ± std over at least three seeds when possible.
- Record the token budget, not only the step count.
- Note whether the model was trained from scratch or loaded from a checkpoint.
- Keep code changes and flags in the row; future readers need to reproduce it.
- A method that is slower but qualitatively different is not a pure failure;
  say what it demonstrated.
