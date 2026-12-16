"""Local-feature transformer experiments.

Two cheap ways to give a tiny language model direct access to local structure:

- a causal depthwise convolution branch in every block (``local_mode="conv"``);
- a learned previous-token embedding added to the input (``local_mode="bigram"``).

Both are gated or additive so the baseline transformer is the starting point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.nn_utils import (
    MLP,
    CausalSelfAttention,
    causal_lm_loss,
    count_parameters,
    init_weights,
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class LocalConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    local_mode: str = "conv"
    conv_kernel: int = 3
    bigram_bias: bool = False
    history: int = 1
    use_attention: bool = True
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.local_mode not in ("none", "conv", "bigram", "both"):
            raise ValueError("local_mode must be 'none', 'conv', 'bigram', or 'both'")
        if self.conv_kernel < 2:
            raise ValueError("conv_kernel must be at least 2")
        if self.history < 1:
            raise ValueError("history must be positive")


class CausalDepthwiseConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.transpose(1, 2)
        hidden = F.pad(hidden, (self.kernel_size - 1, 0))
        hidden = self.conv(hidden)
        return hidden.transpose(1, 2)


class LocalBlock(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        use_conv: bool,
        conv_kernel: int,
        use_attention: bool = True,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
            self.attn = CausalSelfAttention(n_embd, n_head, dropout, bias)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, dropout, bias)
        self.use_conv = use_conv
        if use_conv:
            self.ln_3 = nn.LayerNorm(n_embd, bias=bias)
            self.conv = CausalDepthwiseConv(n_embd, conv_kernel)
            self.conv_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_attention:
            x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        if self.use_conv:
            x = x + torch.tanh(self.conv_gate) * self.conv(self.ln_3(x))
        return x


class LocalGPT(nn.Module):
    arch = "local"

    def __init__(self, config: LocalConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.use_conv = config.local_mode in ("conv", "both")
        self.use_bigram = config.local_mode in ("bigram", "both")
        self.use_bias = config.bigram_bias
        self.use_previous = self.use_bigram or self.use_bias
        if self.use_bigram:
            self.prev_embeds = nn.ModuleList(
                [
                    nn.Embedding(config.vocab_size + 1, config.n_embd)
                    for _ in range(config.history)
                ]
            )
        if self.use_bias:
            self.prev_bias = nn.Embedding(config.vocab_size + 1, config.vocab_size)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                LocalBlock(
                    config.n_embd,
                    config.n_head,
                    self.use_conv,
                    config.conv_kernel,
                    config.use_attention,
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
            if self.use_conv:
                nn.init.normal_(block.conv.conv.weight, mean=0.0, std=0.02)
                nn.init.zeros_(block.conv.conv.bias)
            if block.use_attention:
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
        if self.use_bias:
            nn.init.zeros_(self.prev_bias.weight)
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        extras = self.cfg.local_mode
        if self.use_conv:
            extras += f"/k{self.cfg.conv_kernel}"
        if self.use_bias:
            extras += "/bias"
        if self.cfg.history > 1:
            extras += f"/h{self.cfg.history}"
        if not self.cfg.use_attention:
            extras += "/noattn"
        return f"local-{extras} {self.cfg.n_layer}L/{self.cfg.n_embd}d"

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.wte(idx)
        previous = None
        if self.use_previous:
            start = torch.full(
                (batch, 1),
                self.cfg.vocab_size,
                dtype=torch.long,
                device=idx.device,
            )
            previous = torch.cat([start, idx[:, :-1]], dim=1)
        if self.use_bigram:
            for lag, embed in enumerate(self.prev_embeds, start=1):
                if lag == 1:
                    if previous is None:
                        raise RuntimeError("previous-token index was not built")
                    shifted = previous
                else:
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
        x = self.dropout(x + self.wpe(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if self.use_bias:
            if previous is None:
                raise RuntimeError("previous-token index was not built")
            logits = logits + self.prev_bias(previous)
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
