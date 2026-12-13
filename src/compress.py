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
    DATA_DIR,
    extract_stories,
    fetch_slice,
    join_stories,
    split_stories,
)
from src.tokenizer import (
    ByteTokenizer,
    CharTokenizer,
    Tokenizer,
    train_bpe_cached,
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

    def bits_per_token(self, data: list[int]) -> float:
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
    parser.add_argument(
        "--tokenizer",
        choices=("char", "unicode", "bpe", "byte"),
        default="char",
    )
    parser.add_argument("--bpe-vocab-size", type=int, default=16384)
    parser.add_argument("--bpe-min-frequency", type=int, default=1)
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
    if args.tokenizer == "bpe":
        tokenizer: Tokenizer = train_bpe_cached(
            join_stories(train_stories),
            vocab_size=args.bpe_vocab_size,
            min_frequency=args.bpe_min_frequency,
            cache_dir=DATA_DIR / "tokenizers",
        )
    elif args.tokenizer == "byte":
        tokenizer = ByteTokenizer()
    else:
        tokenizer = CharTokenizer.from_text(join_stories(base))
    train_text = join_stories(train_stories)
    val_text = join_stories(val_stories)
    train = tokenizer.encode(train_text).tolist()
    val = tokenizer.encode(val_text).tolist()

    if isinstance(tokenizer, CharTokenizer):
        candidates = [
            story
            for story in all_stories[args.stories :]
            if set(story).issubset(tokenizer.stoi)
        ][: args.test_stories]
    else:
        candidates = list(all_stories[args.stories :])[: args.test_stories]
    test_text = join_stories(candidates) if candidates else ""
    test = tokenizer.encode(test_text).tolist() if test_text else []

    model = InterpolatedNGram(
        order=args.order,
        discount=args.discount,
        alpha=args.alpha,
        vocab_size=tokenizer.vocab_size,
    )
    fit_started = time.perf_counter()
    model.fit(train)
    fit_elapsed = time.perf_counter() - fit_started

    split_texts = {"train": train_text, "val": val_text, "test": test_text}
    print(
        f"n-gram order {args.order} | tokenizer {tokenizer.kind} | "
        f"vocab {tokenizer.vocab_size} | "
        f"train {len(train):,} tokens | val {len(val):,} | "
        f"test {len(test):,} | fit {fit_elapsed:.1f}s",
        flush=True,
    )
    for name, data in (("train", train), ("val", val), ("test", test)):
        if not data:
            continue
        characters = max(1, len(split_texts[name]))
        tokens_per_char = len(data) / characters
        bits_per_token = model.bits_per_token(data)
        bpc = bits_per_token * tokens_per_char
        print(
            f"{name:5s}: bpc {bpc:.4f} | ppl {2 ** bpc:8.2f} | "
            f"tok/char {tokens_per_char:.3f} | {len(data):,} tokens",
            flush=True,
        )
    print(f"elapsed: {time.perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
