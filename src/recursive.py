"""Recursive-depth decoder: a small stack of transformer blocks applied for
several weight-shared passes, with optional deep supervision.

This is a minimal test of the "test-time compute instead of parameters"
hypothesis behind Universal Transformers, the Hierarchical Reasoning Model, and
the Tiny Recursive Model.  It is not a reproduction of those systems.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from src.nn_utils import (
    TransformerBlock,
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class RecursiveConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    n_recursions: int = 4
    deep_supervision: bool = True
    depth_embeddings: bool = True
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_recursions < 1:
            raise ValueError("n_recursions must be positive")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")


class RecursiveGPT(nn.Module):
    """A transformer stack unrolled for ``n_recursions`` weight-shared passes."""

    arch = "recursive"

    def __init__(self, config: RecursiveConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.depth_emb = (
            nn.Embedding(config.n_recursions, config.n_embd)
            if config.depth_embeddings
            else None
        )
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
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(init_weights)
        for block in self.blocks:
            nn.init.normal_(
                block.attn.proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer * config.n_recursions),
            )
            nn.init.normal_(
                block.mlp.proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer * config.n_recursions),
            )
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"recursive {self.cfg.n_layer}L x {self.cfg.n_recursions} passes/"
            f"{self.cfg.n_embd}d"
        )

    def _recurse(
        self, x: torch.Tensor, targets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        losses: list[torch.Tensor] = []
        logits = None
        for depth in range(self.cfg.n_recursions):
            if self.depth_emb is not None:
                x = x + self.depth_emb.weight[depth]
            for block in self.blocks:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            if targets is not None and (
                self.cfg.deep_supervision or depth == self.cfg.n_recursions - 1
            ):
                losses.append(causal_lm_loss(logits, targets))
        loss = torch.stack(losses).mean() if losses else None
        if logits is None:
            raise RuntimeError("recursive model produced no logits")
        return logits, loss

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        return self.dropout(self.wte(idx) + self.wpe(positions))

    def embed_bags(self, bags: torch.Tensor) -> torch.Tensor:
        _, positions, _ = bags.shape
        if positions > self.cfg.block_size:
            raise ValueError("bag sequence is longer than block_size")
        x = self.wte(bags).mean(dim=2)
        x = x + self.wpe(torch.arange(positions, device=bags.device))
        return self.dropout(x)

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._recurse(x, None)
        return logits

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._recurse(self.embed_tokens(idx), targets)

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
