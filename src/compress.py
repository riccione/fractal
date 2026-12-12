"""Non-neural character n-gram baseline with interpolated absolute discounting.

This is the cheapest control experiment in the radical agenda: how much of
char-level TinyStories can be captured by local statistics alone?  It is not a
neural model and does not use gradients, but it reports the same bits-per-char
metric as the trained models.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import DefaultDict

from src.pipeline import (
    CharTokenizer,
    extract_stories,
    fetch_slice,
    join_stories,
    split_stories,
)

Context = tuple[int, ...]
Counts = DefaultDict[Context, DefaultDict[int, int]]


@dataclass
class InterpolatedNGram:
    order: int = 4
    discount: float = 0.75
    alpha: float = 0.1
    vocab_size: int = 1
    counts: list[Counts] = field(default_factory=list)
    totals: list[DefaultDict[Context, int]] = field(default_factory=list)
    unigram: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError("order must be positive")
        if not 0.0 <= self.discount < 1.0:
            raise ValueError("discount must be in [0, 1)")
        if self.alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if not self.counts:
            self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(self.order + 1)]
            self.totals = [defaultdict(int) for _ in range(self.order + 1)]

    def fit(self, data: list[int]) -> None:
        if not data:
            raise ValueError("cannot fit on empty data")
        self.vocab_size = max(self.vocab_size, max(data) + 1)
        for token in data:
            self.unigram[token] += 1
        for index in range(len(data) - 1):
            target = data[index + 1]
            for order in range(self.order + 1):
                context = tuple(data[max(0, index - order + 1) : index + 1])
                if len(context) < order:
                    continue
                self.counts[order][context][target] += 1
                self.totals[order][context] += 1

    def _unigram_probability(self, token: int) -> float:
        total = sum(self.unigram.values()) + self.alpha * self.vocab_size
        return (self.unigram.get(token, 0) + self.alpha) / total

    def probability(self, context: Context, token: int) -> float:
        for order in range(min(len(context), self.order), -1, -1):
            ctx = context[-order:] if order else ()
            total = self.totals[order].get(ctx)
            if not total:
                continue
            counts = self.counts[order].get(ctx)
            if counts is None:
                continue
            count = counts.get(token, 0)
            types = len(counts)
            backoff_weight = (self.discount * types) / total
            if order == 0:
                return self._unigram_probability(token)
            shorter = self.probability(ctx[1:], token)
            return max(count - self.discount, 0.0) / total + backoff_weight * shorter
        return self._unigram_probability(token)

    def bits_per_char(self, data: list[int]) -> float:
        if len(data) < 2:
            raise ValueError("need at least two tokens")
        total_bits = 0.0
        context: list[int] = [data[0]]
        for index in range(len(data) - 1):
            token = data[index + 1]
            probability = max(self.probability(tuple(context), token), 1e-12)
            total_bits -= math.log2(probability)
            context.append(token)
            if len(context) > self.order:
                context.pop(0)
        return total_bits / (len(data) - 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=int, default=2000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-stories", type=int, default=500)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--discount", type=float, default=0.75)
    parser.add_argument("--alpha", type=float, default=0.1)
    return parser


def run(args: argparse.Namespace) -> None:
    if args.stories < 2:
        raise SystemExit("--stories must be at least 2")
    if args.order < 1:
        raise SystemExit("--order must be positive")
    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be between 0 and 1")
    if args.test_stories < 0:
        raise SystemExit("--test-stories must be non-negative")

    started = time.perf_counter()
    raw = fetch_slice()
    all_stories = extract_stories(raw)
    if len(all_stories) < args.stories:
        raise SystemExit(
            f"slice contains {len(all_stories):,} stories, need {args.stories:,}"
        )
    base = all_stories[: args.stories]
    train_stories, val_stories = split_stories(base, args.val_fraction)
    tokenizer = CharTokenizer.from_text(join_stories(base))
    train = tokenizer.encode(join_stories(train_stories)).tolist()
    val = tokenizer.encode(join_stories(val_stories)).tolist()

    candidates = [
        story
        for story in all_stories[args.stories :]
        if set(story).issubset(tokenizer.stoi)
    ][: args.test_stories]
    test = tokenizer.encode(join_stories(candidates)).tolist() if candidates else []

    model = InterpolatedNGram(
        order=args.order,
        discount=args.discount,
        alpha=args.alpha,
        vocab_size=len(tokenizer.stoi),
    )
    fit_started = time.perf_counter()
    model.fit(train)
    fit_elapsed = time.perf_counter() - fit_started

    print(
        f"n-gram order {args.order} | vocab {len(tokenizer.stoi)} | "
        f"train {len(train):,} chars | val {len(val):,} | "
        f"test {len(test):,} | fit {fit_elapsed:.1f}s",
        flush=True,
    )
    for name, data in (("train", train), ("val", val), ("test", test)):
        if not data:
            continue
        bpc = model.bits_per_char(data)
        print(
            f"{name:5s}: bpc {bpc:.4f} | ppl {2 ** bpc:8.2f} | {len(data):,} chars",
            flush=True,
        )
    print(f"elapsed: {time.perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
