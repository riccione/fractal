"""Masked discrete diffusion language model.

Training corrupts a clean character sequence by replacing a random subset of
tokens with a dedicated mask id and predicts the clean tokens at the masked
positions.  Generation starts from a fully masked suffix and iteratively
unmasks the most confident positions.  The model fits the existing
``forward(idx, targets) -> logits, loss`` contract, but it uses ``idx`` as the
clean sequence and ignores ``targets`` (the shifted next-token tensor produced
by the standard loader).

The resulting loss/BPC is a masked-token proxy, not the autoregressive
next-token BPC.  It is reported separately in the experiment notes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.nn_utils import (
    TransformerBlock,
    count_parameters,
    init_weights,
)


@dataclass(frozen=True, slots=True)
class DiffusionConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.0
    bias: bool = True
    mask_ratio_min: float = 0.05
    mask_ratio_max: float = 1.0
    eval_mask_ratios: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    sampling_steps: int = 32

    def __post_init__(self) -> None:
        if not 0.0 < self.mask_ratio_min <= self.mask_ratio_max <= 1.0:
            raise ValueError("mask ratios must satisfy 0 < min <= max <= 1")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.sampling_steps < 1:
            raise ValueError("sampling_steps must be positive")


class MaskedDiffusionLM(nn.Module):
    """A transformer denoiser over a char vocabulary plus one mask token."""

    arch = "mdlm"

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.cfg = config
        self.mask_id = config.vocab_size
        self.wte = nn.Embedding(config.vocab_size + 1, config.n_embd)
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
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(
            config.n_embd, config.vocab_size, bias=False
        )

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

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        return (
            f"masked-diffusion {self.cfg.n_layer}L/{self.cfg.n_embd}d/"
            f"steps{self.cfg.sampling_steps}"
        )

    def _logits(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.dropout(self.wte(idx) + self.wpe(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def _training_loss(
        self, clean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps = clean.shape
        ratio = (
            torch.rand(batch, 1, device=clean.device)
            * (self.cfg.mask_ratio_max - self.cfg.mask_ratio_min)
            + self.cfg.mask_ratio_min
        )
        mask = torch.rand(batch, steps, device=clean.device) < ratio
        empty = ~mask.any(dim=1, keepdim=True)
        mask = mask | empty
        corrupted = torch.where(mask, self.mask_id, clean)
        logits = self._logits(corrupted)
        loss = F.cross_entropy(
            logits[mask], clean[mask], reduction="mean"
        )
        return logits, loss

    def _eval_loss(
        self, clean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps = clean.shape
        losses: list[torch.Tensor] = []
        last_logits = None
        for ratio in self.cfg.eval_mask_ratios:
            count = max(1, round(steps * ratio))
            mask = torch.zeros(batch, steps, dtype=torch.bool, device=clean.device)
            mask[:, :count] = True
            corrupted = torch.where(mask, self.mask_id, clean)
            logits = self._logits(corrupted)
            losses.append(F.cross_entropy(logits[mask], clean[mask]))
            last_logits = logits
        if last_logits is None:
            raise RuntimeError("diffusion model has no evaluation masks")
        return last_logits, torch.stack(losses).mean()

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # ``targets`` is deliberately ignored: the clean sequence is ``idx``.
        if self.training:
            logits, loss = self._training_loss(idx)
        else:
            logits, loss = self._eval_loss(idx)
        return logits, loss

    @torch.no_grad()
    def _denoise_chunk(
        self,
        context: torch.Tensor,
        chunk_len: int,
        temperature: float,
    ) -> torch.Tensor:
        batch = context.shape[0]
        device = context.device
        current = torch.full(
            (batch, chunk_len), self.mask_id, dtype=torch.long, device=device
        )
        masked = torch.ones(batch, chunk_len, dtype=torch.bool, device=device)
        steps = max(1, min(self.cfg.sampling_steps, chunk_len))
        for step in range(steps):
            if not masked.any():
                break
            logits = self._logits(torch.cat([context, current], dim=1))
            suffix = logits[:, -chunk_len:, :] / temperature
            probabilities = F.softmax(suffix, dim=-1)
            samples = torch.multinomial(
                probabilities.reshape(-1, probabilities.size(-1)), 1
            ).view(batch, chunk_len)
            confidence = probabilities.max(dim=-1).values
            remaining = int(masked.sum(dim=1).min().item())
            take = max(1, remaining // max(1, steps - step))
            scores = confidence.masked_fill(~masked, float("-inf"))
            _, chosen = torch.topk(scores, k=min(take, chunk_len), dim=1)
            rows = torch.arange(batch, device=device).unsqueeze(1)
            current[rows, chosen] = samples[rows, chosen]
            masked[rows, chosen] = False
        if masked.any():
            logits = self._logits(torch.cat([context, current], dim=1))
            suffix = logits[:, -chunk_len:, :] / temperature
            samples = torch.multinomial(
                F.softmax(suffix, dim=-1).reshape(-1, suffix.size(-1)), 1
            ).view(batch, chunk_len)
            current = torch.where(masked, samples, current)
        return current

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if max_new_tokens < 1:
            return idx
        out = idx
        target_length = idx.shape[1] + max_new_tokens
        while out.shape[1] < target_length:
            remaining = target_length - out.shape[1]
            chunk_len = min(max(1, self.cfg.block_size // 2), remaining)
            context_len = self.cfg.block_size - chunk_len
            context = out[:, -context_len:] if context_len > 0 else out[:, :0]
            chunk = self._denoise_chunk(context, chunk_len, temperature)
            out = torch.cat([out, chunk], dim=1)
        return out
