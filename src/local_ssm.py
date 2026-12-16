"""Attention-free recurrent language models with local context embeddings.

This combines the repo's LRU/GLA recurrent blocks with learned embeddings of
the previous ``history`` tokens.  It tests whether the local-context boost that
helped the char transformer also helps attention-free sequence models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from src.nn_utils import (
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)
from src.ssm import GLABlock, LRUBlock, SSMConfig


@dataclass(frozen=True, slots=True)
class LocalSSMConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_embd: int = 64
    expand: int = 2
    chunk_size: int = 16
    kind: str = "lru"
    history: int = 3
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("lru", "gla"):
            raise ValueError("kind must be 'lru' or 'gla'")
        if self.expand < 1:
            raise ValueError("expand must be positive")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.history < 0:
            raise ValueError("history must be non-negative")


class LocalSSM(nn.Module):
    arch = "local-ssm"

    def __init__(self, config: LocalSSMConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.prev_embeds = nn.ModuleList(
            [
                nn.Embedding(config.vocab_size + 1, config.n_embd)
                for _ in range(config.history)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)
        block_config = SSMConfig(
            vocab_size=config.vocab_size,
            block_size=config.block_size,
            n_layer=config.n_layer,
            n_embd=config.n_embd,
            expand=config.expand,
            chunk_size=config.chunk_size,
            dropout=config.dropout,
            bias=config.bias,
            kind=config.kind,
        )
        block_type = LRUBlock if config.kind == "lru" else GLABlock
        self.blocks = nn.ModuleList(
            [block_type(block_config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(init_weights)
        for block in self.blocks:
            nn.init.normal_(
                block.out_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer),
            )
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"local-{self.cfg.kind.upper()} h{self.cfg.history} "
            f"{self.cfg.n_layer}L/{self.cfg.n_embd}d/x{self.cfg.expand}"
        )

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        batch, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        x = self.wte(idx)
        for lag, embed in enumerate(self.prev_embeds, start=1):
            if lag >= steps:
                break
            start = torch.full(
                (batch, lag),
                self.cfg.vocab_size,
                dtype=torch.long,
                device=idx.device,
            )
            shifted = torch.cat([start, idx[:, :-lag]], dim=1)
            x = x + embed(shifted)
        return self.dropout(x)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embed_tokens(idx)
        for block in self.blocks:
            x = x + block(x)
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
