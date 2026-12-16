"""A causal one-dimensional neural cellular automaton language model.

Every position starts from a token embedding.  A shared, depthwise causal
convolution plus a small MLP is applied repeatedly with gated residual updates.
The same local rule is used everywhere and at every iteration, which is the
cellular-automaton / self-similar part.  Causality is enforced by left-only
padding, so a position never sees future tokens.
"""

from __future__ import annotations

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


@dataclass(frozen=True, slots=True)
class NCAConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 64
    n_steps: int = 4
    kernel_size: int = 3
    history: int = 0
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_steps < 1:
            raise ValueError("n_steps must be positive")
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        if self.history < 0:
            raise ValueError("history must be non-negative")


class NCA(nn.Module):
    """Weight-shared causal cellular-automaton stack."""

    arch = "nca"

    def __init__(self, config: NCAConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.prev_embeds = nn.ModuleList(
            [
                nn.Embedding(config.vocab_size + 1, config.n_embd)
                for _ in range(config.history)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)
        self.norm_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.conv = nn.Conv1d(
            config.n_embd,
            config.n_embd,
            config.kernel_size,
            groups=config.n_embd,
            bias=config.bias,
        )
        self.norm_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
        )
        self.gate = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(init_weights)
        self.lm_head.weight = self.wte.weight

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        history = f"/h{self.cfg.history}" if self.cfg.history else ""
        return (
            f"NCA {self.cfg.n_steps}steps/k{self.cfg.kernel_size}/"
            f"{self.cfg.n_embd}d{history}"
        )

    def _local_rule(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.norm_1(x).transpose(1, 2)
        hidden = F.pad(hidden, (self.cfg.kernel_size - 1, 0))
        hidden = self.conv(hidden).transpose(1, 2)
        hidden = self.mlp(self.norm_2(hidden))
        gate = torch.sigmoid(self.gate(x))
        return x + gate * hidden

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        batch, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.wte(idx) + self.wpe(positions)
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

    def embed_bags(self, bags: torch.Tensor) -> torch.Tensor:
        _, positions, _ = bags.shape
        if positions > self.cfg.block_size:
            raise ValueError("bag sequence is longer than block_size")
        x = self.wte(bags).mean(dim=2)
        x = x + self.wpe(torch.arange(positions, device=bags.device))
        return self.dropout(x)

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.cfg.n_steps):
            x = self._local_rule(x)
        return self.lm_head(self.ln_f(x))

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
