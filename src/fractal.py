"""A minimal causal multi-scale / fractal hierarchy.

The sequence is split into fixed-size chunks.  A shared transformer block mixes
tokens inside each chunk, a second pass mixes the chunk summaries, and the
previous chunk summary is fed back into the next chunk.  The same block is
reused at every level and pass, which is the self-similar / fractal part.

This is a two-level causal hierarchy, not a full implementation of the MIT
Fractal Generative Models.  It is a deliberate first probe: does hierarchy help
BPC per FLOP at small scale?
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
class FractalConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 1
    n_head: int = 4
    n_embd: int = 64
    chunk_size: int = 16
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")


class FractalHierarchy(nn.Module):
    """Two-level causal hierarchy with a shared transformer block."""

    arch = "fractal"

    def __init__(self, config: FractalConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.level_emb = nn.Embedding(2, config.n_embd)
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
                std=0.02 / math.sqrt(2 * config.n_layer * 3),
            )
            nn.init.normal_(
                block.mlp.proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer * 3),
            )
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"fractal 2-level C{self.cfg.chunk_size} "
            f"x{self.cfg.n_layer} shared/{self.cfg.n_embd}d"
        )

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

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
        batch, steps, _ = x.shape
        chunk = self.cfg.chunk_size
        pad = (-steps) % chunk
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        padded = steps + pad
        chunks = padded // chunk

        # Level 0: local causal mixing inside every chunk.
        local = x.view(batch, chunks, chunk, self.cfg.n_embd)
        local = local + self.level_emb.weight[0]
        local = self._mix(local.reshape(batch * chunks, chunk, self.cfg.n_embd))
        local = local.view(batch, chunks, chunk, self.cfg.n_embd)

        # Level 1: causal mixing over chunk summaries.
        summaries = local[:, :, -1, :] + self.level_emb.weight[1]
        summaries = self._mix(summaries)

        # Feed the previous chunk summary back into each chunk.
        context = torch.zeros_like(summaries)
        context[:, 1:] = summaries[:, :-1]
        local = local + context[:, :, None, :]

        # A second local pass with the hierarchical context.
        local = self._mix(local.reshape(batch * chunks, chunk, self.cfg.n_embd))
        local = local.view(batch, chunks, chunk, self.cfg.n_embd)
        x = local.reshape(batch, padded, self.cfg.n_embd)[:, :steps]

        return self.lm_head(self.ln_f(self.dropout(x)))

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.forward_embeddings(self.embed_tokens(idx))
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
