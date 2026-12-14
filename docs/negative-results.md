# Negative results log

A failed experiment is only useful if the budget and configuration are recorded.
Add a row for every run that was abandoned or that lost clearly, including
negative results that were expected.

| date | experiment | config / command | budget | result | interpretation |
| --- | --- | --- | --- | --- | --- |
| 2026-12-13 | `lowrank-r32/r16/r8`, `recursive-1x4` | `src.compare --variants lowrank-r32 lowrank-r16 lowrank-r8 recursive-1x4` | 150 steps, 260 stories, ctx 128, 1 seed | BPC 3.865 / 3.869 / 3.939 and 3.946 vs GPT 4L 3.825 | Naive low-rank and aggressive fixed recursion are dominated by a shallower dense model at 0.2M; see `docs/efficiency-probes.md`. Low-rank still needs Spectron/Muon and large GEMMs. |
| YYYY-MM-DD | e.g. `lru` | `src.compare --variants lru --seeds 1337` | 2,000 steps, ctx 128 | test BPC X vs GPT Y | e.g. no gain at short context |

Guidelines:

- Report mean ± std over at least three seeds when possible.
- Record the token budget, not only the step count.
- Note whether the model was trained from scratch or loaded from a checkpoint.
- Keep code changes and flags in the row; future readers need to reproduce it.
- A method that is slower but qualitatively different is not a pure failure;
  say what it demonstrated.
