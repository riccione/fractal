"""Low-rank decoder: a GPT-shaped stack whose non-embedding matrices are
factorized as ``W = U V`` with a small bottleneck rank.

This is a minimal test of native low-rank pretraining.  It is not a
reproduction of Spectron or of structured low-rank + Muon recipes: there is no
spectral renormalization, orthogonalization, or Muon optimizer.  The goal is to
measure the parameter/quality tradeoff at 0.2M scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.nn_utils import (
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)


class LowRankLinear(nn.Module):
    """A linear map with a rank-``rank`` bottleneck.

    The bias lives on the up-projection, so the factorized weight is
    ``up.weight @ down.weight`` plus one bias vector.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        if rank >= min(in_features, out_features):
            raise ValueError(
                "rank must be smaller than both input and output dimensions"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class LowRankCausalSelfAttention(nn.Module):
    """Causal multi-head attention with low-rank qkv and output projections."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        rank: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.qkv = LowRankLinear(n_embd, 3 * n_embd, rank, bias=bias)
        self.proj = LowRankLinear(n_embd, n_embd, rank, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        query, key, value = self.qkv(x).split(channels, dim=2)
        query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.proj(out)


class LowRankMLP(nn.Module):
    """The 4x GELU feed-forward block with low-rank input and output maps."""

    def __init__(
        self,
        n_embd: int,
        rank: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.fc = LowRankLinear(n_embd, 4 * n_embd, rank, bias=bias)
        self.proj = LowRankLinear(4 * n_embd, n_embd, rank, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class LowRankBlock(nn.Module):
    """Pre-layer-norm transformer block with factorized linear layers."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        rank: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = LowRankCausalSelfAttention(
            n_embd, n_head, rank, dropout, bias
        )
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = LowRankMLP(n_embd, rank, dropout, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


@dataclass(frozen=True, slots=True)
class LowRankConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    rank: int = 16
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.rank < 1 or self.rank >= self.n_embd:
            raise ValueError("rank must be in [1, n_embd)")


class LowRankGPT(nn.Module):
    """A GPT-shaped decoder with low-rank attention and MLP matrices."""

    arch = "lowrank"

    def __init__(self, config: LowRankConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                LowRankBlock(
                    config.n_embd,
                    config.n_head,
                    config.rank,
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
            for layer in (block.attn.qkv, block.attn.proj, block.mlp.fc, block.mlp.proj):
                nn.init.normal_(
                    layer.down.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(layer.in_features),
                )
                nn.init.normal_(
                    layer.up.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(layer.rank),
                )
            nn.init.normal_(
                block.attn.proj.up.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer),
            )
            nn.init.normal_(
                block.mlp.proj.up.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * config.n_layer),
            )
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"lowrank {self.cfg.n_layer}L/{self.cfg.n_embd}d/"
            f"r{self.cfg.rank}"
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        steps = idx.shape[1]
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.dropout(self.wte(idx) + self.wpe(positions))
        for block in self.blocks:
            x = block(x)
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
