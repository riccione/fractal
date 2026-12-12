# Negative results log

A failed experiment is only useful if the budget and configuration are recorded.
Add a row for every run that was abandoned or that lost clearly, including
negative results that were expected.

| date | experiment | config / command | budget | result | interpretation |
| --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | e.g. `lru` | `src.compare --variants lru --seeds 1337` | 2,000 steps, ctx 128 | test BPC X vs GPT Y | e.g. no gain at short context |

Guidelines:

- Report mean ± std over at least three seeds when possible.
- Record the token budget, not only the step count.
- Note whether the model was trained from scratch or loaded from a checkpoint.
- Keep code changes and flags in the row; future readers need to reproduce it.
- A method that is slower but qualitatively different is not a pure failure;
  say what it demonstrated.
