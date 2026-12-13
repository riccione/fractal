"""Mixture-of-Depths (MoD) lite.

Each layer has a lightweight router that scores every token.  Only a fixed
capacity fraction of tokens (top-k per sequence) goes through the transformer
block; the rest skip it through the residual path.  A learned gate scales the
block update so the router receives gradients through the selected tokens.

This is a training-oriented MoD-lite.  It compacts the selected tokens before
attention, so attention is computed among the selected tokens only.  It does
not implement the paper's predictor-based sampling path or a KV cache that
stores only routed tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from src.nn_utils import (
    TransformerBlock,
    causal_lm_loss,
    init_weights,
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class MoDConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    capacity: float = 0.5
    first_layer_dense: bool = True
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 < self.capacity <= 1.0:
            raise ValueError("capacity must be in (0, 1]")


class MoD(nn.Module):
    """A transformer stack with per-layer top-k token routing."""

    arch = "mod"

    def __init__(self, config: MoDConfig) -> None:
        super().__init__()
        self.cfg = config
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
            [nn.Linear(config.n_embd, 1, bias=True) for _ in range(config.n_layer)]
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
        return sum(parameter.numel() for parameter in self.parameters())

    def describe(self) -> str:
        mode = "first-dense" if self.cfg.first_layer_dense else "all-routed"
        return (
            f"MoD {self.cfg.n_layer}L/{self.cfg.n_embd}d/"
            f"cap {self.cfg.capacity:.2f}/{mode}"
        )

    def _select(
        self,
        x: torch.Tensor,
        layer: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return selected states, positions, and gates for one layer."""
        batch, steps, channels = x.shape
        if layer == 0 and self.cfg.first_layer_dense:
            positions = torch.arange(steps, device=x.device)
            positions = positions.unsqueeze(0).expand(batch, steps)
            gates = torch.ones(batch, steps, device=x.device, dtype=x.dtype)
            return x, positions, gates

        scores = self.routers[layer](x).squeeze(-1)
        target = min(steps, max(1, math.ceil(steps * self.cfg.capacity)))
        selected_scores, positions = torch.topk(scores, target, dim=1)
        positions, order = torch.sort(positions, dim=1)
        selected_scores = torch.gather(selected_scores, 1, order)
        gates = torch.sigmoid(selected_scores)
        selected = torch.gather(
            x, 1, positions.unsqueeze(-1).expand(-1, -1, channels)
        )
        return selected, positions, gates

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        steps = idx.shape[1]
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.dropout(self.wte(idx) + self.wpe(positions))
        self.last_active_counts = []

        for layer, block in enumerate(self.blocks):
            selected, selected_positions, gates = self._select(x, layer)
            self.last_active_counts.append(selected.shape[1])
            z = block(selected)
            selected = selected + gates.unsqueeze(-1) * (z - selected)
            x = x.scatter(
                1,
                selected_positions.unsqueeze(-1).expand(
                    -1, -1, self.cfg.n_embd
                ),
                selected,
            )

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
