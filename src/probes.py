"""Small synthetic capability probes for trained checkpoints.

These are diagnostic tasks, not training objectives.  They ask whether a model
can copy, induce a repeated bigram, close brackets, and recall an entity's
attribute at a distance.  They are deliberately tiny and use token ids from the
model vocabulary, so they work with every architecture in the repo.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.pipeline import ROOT, build_model
from src.runtime import (
    configure_runtime,
    device_label,
    resolve_arch_device,
    resolve_device,
)

TASKS = ("copy", "induction", "brackets", "entity")


@dataclass(frozen=True, slots=True)
class ProbeBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def make_copy_batch(
    batch: int, length: int, vocab: int, generator: torch.Generator
) -> ProbeBatch:
    if vocab < 3:
        raise ValueError("copy probe needs at least three tokens")
    symbols = max(2, min(vocab - 1, 8))
    delimiter = symbols
    half = max(2, length // 2)
    sequence = torch.randint(0, symbols, (batch, half), generator=generator)
    inputs = torch.cat(
        [sequence, torch.full((batch, 1), delimiter), sequence[:, :-1]], dim=1
    )
    targets = torch.cat(
        [torch.zeros(batch, half, dtype=torch.long), sequence], dim=1
    )
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    mask[:, half:] = True
    return ProbeBatch(inputs, targets, mask)


def make_induction_batch(
    batch: int, length: int, vocab: int, generator: torch.Generator
) -> ProbeBatch:
    symbols = max(2, min(vocab - 1, 8))
    sequence = torch.randint(0, symbols, (batch, length), generator=generator)
    keys = torch.randint(0, symbols, (batch, 1), generator=generator)
    values = torch.randint(0, symbols, (batch, 1), generator=generator)
    sequence[:, 0:1] = keys
    sequence[:, 1:2] = values
    sequence[:, -1:] = keys
    targets = sequence.clone()
    targets[:, -1:] = values
    mask = torch.zeros_like(sequence, dtype=torch.bool)
    mask[:, -1] = True
    return ProbeBatch(sequence, targets, mask)


def make_bracket_batch(
    batch: int, length: int, vocab: int, generator: torch.Generator
) -> ProbeBatch:
    if vocab < 2:
        raise ValueError("brackets probe needs at least two tokens")
    length = max(4, length - (length % 2))
    tokens = torch.zeros(batch, length, dtype=torch.long)
    half = length // 2
    for row in range(batch):
        opens_left = half
        closes_left = half
        depth = 0
        for position in range(length):
            if position == length - 1:
                take_close = True
            elif opens_left == 0:
                take_close = True
            elif closes_left == 0 or depth == 0:
                take_close = False
            else:
                take_close = bool(
                    torch.randint(0, 2, (1,), generator=generator).item()
                )
            if take_close:
                tokens[row, position] = 1
                closes_left -= 1
                depth -= 1
            else:
                tokens[row, position] = 0
                opens_left -= 1
                depth += 1
    targets = torch.cat(
        [tokens[:, 1:], torch.zeros(batch, 1, dtype=torch.long)], dim=1
    )
    mask = torch.ones_like(tokens, dtype=torch.bool)
    mask[:, 0] = False
    return ProbeBatch(tokens, targets, mask)


def make_entity_batch(
    batch: int, length: int, vocab: int, generator: torch.Generator
) -> ProbeBatch:
    if vocab < 10:
        raise ValueError("entity probe needs at least ten tokens")
    names = torch.randint(0, 4, (batch, 1), generator=generator)
    objects = torch.randint(4, 8, (batch, 1), generator=generator)
    other_names = torch.randint(0, 4, (batch, 1), generator=generator)
    other_objects = torch.randint(4, 8, (batch, 1), generator=generator)
    separator = torch.full((batch, 1), 8, dtype=torch.long)
    inputs = torch.cat(
        [names, objects, separator, other_names, other_objects, separator, names],
        dim=1,
    )
    targets = inputs.clone()
    targets[:, -1:] = objects
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    mask[:, -1] = True
    return ProbeBatch(inputs, targets, mask)


def make_batch(
    task: str,
    batch: int,
    length: int,
    vocab: int,
    seed: int,
    block_size: int,
) -> ProbeBatch:
    if task not in TASKS:
        raise ValueError(f"unknown probe: {task}")
    if task == "entity":
        length = 7
    if length > block_size:
        raise ValueError(
            f"probe length {length} exceeds model block_size {block_size}"
        )
    generator = _generator(seed)
    if task == "copy":
        return make_copy_batch(batch, length, vocab, generator)
    if task == "induction":
        return make_induction_batch(batch, length, vocab, generator)
    if task == "brackets":
        return make_bracket_batch(batch, length, vocab, generator)
    return make_entity_batch(batch, length, vocab, generator)


@torch.no_grad()
def evaluate_probe(
    model: torch.nn.Module,
    task: str,
    batch: int,
    length: int,
    batches: int,
    seed: int,
) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    vocab = int(model.cfg.vocab_size)
    block_size = int(model.cfg.block_size)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    for index in range(batches):
        probe = make_batch(
            task, batch, length, vocab, seed + index, block_size
        )
        inputs = probe.inputs.to(device)
        targets = probe.targets.to(device)
        mask = probe.mask.to(device)
        logits, _ = model(inputs)
        selected = logits[mask]
        expected = targets[mask]
        total_loss += float(F.cross_entropy(selected, expected, reduction="sum"))
        total_correct += int((selected.argmax(dim=-1) == expected).sum())
        total_tokens += int(expected.numel())
    return {
        "loss": total_loss / total_tokens,
        "accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
    }


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(payload.get("arch", "gpt"), payload["config"])
    model.load_state_dict(payload["model_state"])
    return model, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt"
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--length",
        type=int,
        default=32,
        help="probe sequence length; entity uses a fixed length of 7",
    )
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--json", action="store_true", help="print JSON only")
    return parser


def run(args: argparse.Namespace) -> None:
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    if args.batch < 1 or args.batches < 1 or args.length < 2:
        raise SystemExit("batch, batches, and length must be positive")
    model, payload = load_checkpoint(args.checkpoint)
    arch = payload.get("arch", "gpt")
    device = resolve_arch_device(resolve_device(args.device), arch)
    configure_runtime(args.seed, args.threads, device)
    model = model.to(device)
    results = {
        task: evaluate_probe(
            model, task, args.batch, args.length, args.batches, args.seed
        )
        for task in args.tasks
    }
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
        return
    print(
        f"checkpoint: {args.checkpoint} | arch {arch} | "
        f"device {device_label(device)}",
        flush=True,
    )
    for task, metrics in results.items():
        print(
            f"{task:9s}: acc {metrics['accuracy']:.3f} | "
            f"loss {metrics['loss']:.4f} | tokens {metrics['tokens']}",
            flush=True,
        )


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
