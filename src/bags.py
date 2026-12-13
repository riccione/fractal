"""Bag batches and multi-hot cross-entropy for Token Superposition Training.

A bag contains ``bag_size`` contiguous base tokens.  During the superposition
phase the model embeds each bag by averaging its token embeddings and predicts
the next bag.  The multi-hot objective is equivalent to the mean of the ordinary
cross-entropy terms for the tokens in the target bag, so no dense multi-hot
matrix or additional head is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True, slots=True)
class BagBatch:
    inputs: torch.Tensor  # (batch, positions, bag_size)
    targets: torch.Tensor  # (batch, positions, bag_size)


def make_bag_batch(
    data: torch.Tensor,
    batch_size: int,
    positions: int,
    bag_size: int,
    generator: torch.Generator,
) -> BagBatch:
    if batch_size < 1 or positions < 1 or bag_size < 1:
        raise ValueError("batch_size, positions, and bag_size must be positive")
    window = (positions + 1) * bag_size
    if data.numel() <= window:
        raise ValueError("dataset is too short for the requested bag window")
    starts = torch.randint(
        0, data.numel() - window, (batch_size,), generator=generator
    )
    samples = torch.stack(
        [data[start : start + window] for start in starts.tolist()]
    )
    bags = samples.view(batch_size, positions + 1, bag_size)
    return BagBatch(inputs=bags[:, :-1], targets=bags[:, 1:])


def make_bag_eval_batches(
    data: torch.Tensor,
    batch_size: int,
    positions: int,
    bag_size: int,
    n_batches: int,
    seed: int,
) -> list[BagBatch]:
    generator = torch.Generator().manual_seed(seed)
    return [
        make_bag_batch(data, batch_size, positions, bag_size, generator)
        for _ in range(n_batches)
    ]


def bag_mce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weighting: str = "uniform",
) -> torch.Tensor:
    """Mean cross-entropy over the tokens in each target bag."""
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, positions, vocab)")
    if targets.ndim != 3:
        raise ValueError("targets must have shape (batch, positions, bag_size)")
    if logits.shape[:2] != targets.shape[:2]:
        raise ValueError("logits and targets disagree on batch/positions")
    bag_size = targets.shape[-1]
    flat_logits = logits.reshape(-1, logits.size(-1))
    losses = torch.stack(
        [
            F.cross_entropy(flat_logits, targets[:, :, index].reshape(-1))
            for index in range(bag_size)
        ]
    )
    if weighting == "uniform":
        return losses.mean()
    if weighting == "power":
        weights = torch.arange(
            1, bag_size + 1, device=losses.device, dtype=losses.dtype
        ).reciprocal()
        return (losses * weights).sum() / weights.sum()
    raise ValueError(f"unknown bag weighting: {weighting}")


def bag_logits(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    if not hasattr(model, "embed_bags") or not hasattr(model, "forward_embeddings"):
        raise TypeError(
            f"{type(model).__name__} does not support bag training"
        )
    return model.forward_embeddings(model.embed_bags(inputs))


@torch.no_grad()
def estimate_bag_loss(
    model: nn.Module,
    batches: list[BagBatch],
    weighting: str = "uniform",
) -> float:
    model.eval()
    total = 0.0
    for batch in batches:
        logits = bag_logits(model, batch.inputs.to(next(model.parameters()).device))
        targets = batch.targets.to(logits.device)
        total += bag_mce_loss(logits, targets, weighting).item()
    return total / len(batches)
