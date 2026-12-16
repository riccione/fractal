"""Cheap statistical n-gram prior for residual language modeling.

The prior is an interpolated absolute-discount n-gram model fit on the training
tokens.  It can be added to neural logits as a fixed log-probability bias:

    logits = transformer_logits + alpha * prior_log_probs

This turns the transformer into a learned residual over local statistics.  The
prior can be held fixed or annealed to zero so the transformer internalizes the
local signal.  The table construction below is much faster than calling the
scalar ``InterpolatedNGram.probability`` method for every token and vocabulary
entry.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from src.compress import InterpolatedNGram


class NgramPrior:
    """Interpolated n-gram prior with cached full-vocabulary distributions."""

    def __init__(
        self,
        order: int = 4,
        discount: float = 0.75,
        alpha: float = 0.1,
        vocab_size: int = 1,
    ) -> None:
        if order < 1:
            raise ValueError("order must be positive")
        if not 0.0 <= discount < 1.0:
            raise ValueError("discount must be in [0, 1)")
        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        self.order = order
        self.discount = discount
        self.alpha = alpha
        self.vocab_size = vocab_size
        self._ngram: InterpolatedNGram | None = None
        self._cache: dict[tuple[int, ...], np.ndarray] = {}
        self._unigram: np.ndarray | None = None

    def fit(self, data: Sequence[int]) -> None:
        tokens = [int(token) for token in data]
        if not tokens:
            raise ValueError("cannot fit on empty data")
        ngram = InterpolatedNGram(
            order=self.order,
            discount=self.discount,
            alpha=self.alpha,
            vocab_size=self.vocab_size,
        )
        ngram.fit(tokens)
        self._ngram = ngram
        self.vocab_size = max(self.vocab_size, ngram.vocab_size)
        counts = np.zeros(self.vocab_size, dtype=np.float64)
        for token, count in ngram.unigram.items():
            counts[token] = count
        total = counts.sum() + self.alpha * self.vocab_size
        self._unigram = ((counts + self.alpha) / total).astype(np.float32)
        self._cache = {(): self._unigram}

    def distribution(self, context: Sequence[int]) -> np.ndarray:
        if self._ngram is None or self._unigram is None:
            raise RuntimeError("prior must be fitted before use")
        if len(context) > self.order:
            context = context[-self.order :]
        key = tuple(int(token) for token in context)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if not key:
            return self._unigram
        length = len(key)
        total = self._ngram.totals[length].get(key)
        counts = self._ngram.counts[length].get(key)
        if total and counts:
            shorter = self.distribution(key[1:])
            backoff = self.discount * len(counts) / total
            distribution = shorter * backoff
            for token, count in counts.items():
                distribution[token] += max(count - self.discount, 0.0) / total
            distribution = distribution.astype(np.float32, copy=False)
        else:
            distribution = self.distribution(key[1:]).copy()
        self._cache[key] = distribution
        return distribution

    def log_prob_table(self, data: Sequence[int]) -> torch.Tensor:
        """Return ``(len(data), vocab_size)`` log-probabilities per position."""
        if self._ngram is None:
            raise RuntimeError("prior must be fitted before use")
        tokens = [int(token) for token in data]
        table = np.empty((len(tokens), self.vocab_size), dtype=np.float32)
        history: list[int] = []
        for index, token in enumerate(tokens):
            context = tuple(history[-self.order :]) if self.order else ()
            distribution = self.distribution(context)
            table[index] = np.log(np.maximum(distribution, 1e-12))
            history.append(token)
        return torch.from_numpy(table)

    def summary(self) -> dict[str, int | float]:
        if self._ngram is None:
            raise RuntimeError("prior must be fitted before use")
        context_entries = sum(
            len(table) for table in self._ngram.counts
        )
        token_entries = sum(
            len(targets)
            for table in self._ngram.counts
            for targets in table.values()
        )
        return {
            "order": self.order,
            "discount": self.discount,
            "alpha": self.alpha,
            "vocab_size": self.vocab_size,
            "unique_contexts": context_entries,
            "count_entries": token_entries,
            "train_tokens": int(sum(self._ngram.unigram.values())),
        }
