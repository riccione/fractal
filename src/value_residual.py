"""Value-residual transformer experiments.

ResFormer-style value residuals mix the first layer's value vectors into later
attention layers.  ``mode="residual"`` keeps the current layer's value and
learns a convex fusion with the first-layer value.  ``mode="shared"`` reuses the
first-layer value directly (SVFormer-lite) and drops the value projection from
later layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.nn_utils import (
    MLP,
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class ValueResidualConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    mode: str = "residual"
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.mode not in ("residual", "shared"):
            raise ValueError("mode must be 'residual' or 'shared'")


class ValueResidualAttention(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        layer: int,
        mode: str,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.layer = layer
        self.mode = mode
        if layer == 0 or mode == "residual":
            self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        else:
            self.qk = nn.Linear(n_embd, 2 * n_embd, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        if layer > 0 and mode == "residual":
            self.value_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        first_value: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, channels = x.shape
        if self.layer == 0 or self.mode == "residual":
            query, key, value = self.qkv(x).split(channels, dim=2)
        else:
            query, key = self.qk(x).split(channels, dim=2)
            if first_value is None:
                raise RuntimeError("later shared-value layers need a first value")
            value = first_value.transpose(1, 2).reshape(
                batch, steps, channels
            )
        query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        if first_value is None:
            first_value = value
        elif self.mode == "residual":
            gate = torch.sigmoid(self.value_gate)
            value = (1.0 - gate) * value + gate * first_value
        else:
            value = first_value
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.proj(out), first_value


class ValueResidualBlock(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        layer: int,
        mode: str,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = ValueResidualAttention(
            n_embd, n_head, layer, mode, dropout, bias
        )
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, dropout, bias)

    def forward(
        self,
        x: torch.Tensor,
        first_value: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, first_value = self.attn(self.ln_1(x), first_value)
        x = x + attn_out
        return x + self.mlp(self.ln_2(x)), first_value


class ValueResidualGPT(nn.Module):
    arch = "value-residual"

    def __init__(self, config: ValueResidualConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                ValueResidualBlock(
                    config.n_embd,
                    config.n_head,
                    layer,
                    config.mode,
                    config.dropout,
                    config.bias,
                )
                for layer in range(config.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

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
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"value-{self.cfg.mode} {self.cfg.n_layer}L/"
            f"{self.cfg.n_embd}d"
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        steps = idx.shape[1]
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.dropout(self.wte(idx) + self.wpe(positions))
        first_value: torch.Tensor | None = None
        for block in self.blocks:
            x, first_value = block(x, first_value)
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
