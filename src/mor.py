"""Mixture-of-Recursions (MoR) lite.

A shared transformer stack is applied for several recursion steps.  An
expert-choice router keeps only a capacity-controlled top-k subset of tokens
active at each deeper step.  Tokens that exit keep their current hidden state.

This is a training-oriented MoR-lite: it uses per-sequence top-k compaction and
recursion-wise attention.  It does not implement depth-wise inference batching
or persistent recursive KV caches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.nn_utils import (
    TransformerBlock,
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class MoRConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    n_recursions: int = 2
    router: str = "expert"
    capacity: tuple[float, ...] = ()
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_recursions < 1:
            raise ValueError("n_recursions must be positive")
        if self.router != "expert":
            raise ValueError("MoR-lite currently supports expert routing only")
        if self.capacity:
            if len(self.capacity) != self.n_recursions:
                raise ValueError("capacity length must equal n_recursions")
            if abs(self.capacity[0] - 1.0) > 1e-6:
                raise ValueError("the first recursion must keep all tokens")
            if any(not 0.0 < value <= 1.0 for value in self.capacity):
                raise ValueError("capacities must be in (0, 1]")


class MoR(nn.Module):
    arch = "mor"

    def __init__(self, config: MoRConfig) -> None:
        super().__init__()
        self.cfg = config
        if config.capacity:
            self.capacity = config.capacity
        else:
            self.capacity = tuple(
                [1.0]
                + [
                    (config.n_recursions - depth) / config.n_recursions
                    for depth in range(1, config.n_recursions)
                ]
            )
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.n_embd,
                    config.n_head,
                    config.dropout,
                    config.bias,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.routers = nn.ModuleList(
            [nn.Linear(config.n_embd, 1, bias=True) for _ in range(config.n_recursions)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.last_active_counts: list[int] = []

        self.apply(init_weights)
        for block in self.blocks:
            nn.init.normal_(
                block.attn.proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer),
            )
            nn.init.normal_(
                block.mlp.proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer),
            )
        for router in self.routers:
            nn.init.constant_(router.bias, 1.0)
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"MoR {self.cfg.n_layer}L x {self.cfg.n_recursions} rec/"
            f"{self.cfg.n_embd}d/cap "
            + ",".join(f"{value:.2f}" for value in self.capacity)
        )

    def _select(
        self,
        x: torch.Tensor,
        active: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return selected states, positions, and gates for one recursion."""
        batch, steps, channels = x.shape
        width = active.shape[1]
        x_active = torch.gather(
            x, 1, active.unsqueeze(-1).expand(-1, -1, channels)
        )
        gates = torch.sigmoid(self.routers[depth](x_active).squeeze(-1))
        target = min(
            width, max(1, math.ceil(steps * self.capacity[depth]))
        )
        if target < width:
            _, local = torch.topk(gates, target, dim=1)
            positions = torch.gather(active, 1, local)
            gates = torch.gather(gates, 1, local)
        else:
            positions = active
        positions, order = torch.sort(positions, dim=1)
        gates = torch.gather(gates, 1, order)
        selected = torch.gather(
            x, 1, positions.unsqueeze(-1).expand(-1, -1, channels)
        )
        return selected, positions, gates

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.dropout(self.wte(idx) + self.wpe(positions))
        active = positions.unsqueeze(0).expand(batch, steps)
        self.last_active_counts = []

        for depth in range(self.cfg.n_recursions):
            selected, selected_positions, gates = self._select(
                x, active, depth
            )
            self.last_active_counts.append(selected.shape[1])
            z = selected
            for block in self.blocks:
                z = block(z)
            selected = selected + gates.unsqueeze(-1) * (z - selected)
            x = x.scatter(
                1,
                selected_positions.unsqueeze(-1).expand(
                    -1, -1, self.cfg.n_embd
                ),
                selected,
            )
            active = selected_positions

        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = causal_lm_loss(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            idx = torch.cat(
                [idx, sample_next_token(logits[:, -1, :], temperature)], dim=1
            )
        return idx
