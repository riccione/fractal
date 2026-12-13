"""A small byte-level fixed-patch model ("BLT-lite").

Bytes are grouped into non-overlapping patches of ``patch_size`` bytes.  Each
patch is represented by the mean of its byte embeddings.  A global transformer
runs over patch positions, and a lightweight byte-position head predicts all
bytes of the next patch.  This is a compression probe, not a full reproduction
of the Byte Latent Transformer: the local cross-attention encoder/decoder and
dynamic entropy patching are intentionally omitted.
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
class PatchConfig:
    vocab_size: int = 256
    block_size: int = 512
    patch_size: int = 4
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 256:
            raise ValueError("byte-patch models need at least 256 byte tokens")
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        if self.block_size % self.patch_size != 0:
            raise ValueError("block_size must be divisible by patch_size")
        if self.block_size // self.patch_size < 2:
            raise ValueError("block_size must contain at least two patches")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")


class BytePatchLM(nn.Module):
    arch = "byte-patch"

    def __init__(self, config: PatchConfig) -> None:
        super().__init__()
        self.cfg = config
        self.n_patches = config.block_size // config.patch_size
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.patch_pos = nn.Embedding(self.n_patches, config.n_embd)
        self.byte_pos = nn.Embedding(config.patch_size, config.n_embd)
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
        self.byte_head = nn.Linear(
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
            f"byte-patch T{self.cfg.patch_size}/"
            f"{self.cfg.n_layer}L/{self.cfg.n_embd}d/"
            f"{self.n_patches} patches"
        )

    def _patch_embeddings(self, patches: torch.Tensor) -> torch.Tensor:
        _, positions, _ = patches.shape
        if positions > self.n_patches:
            raise ValueError("bag sequence is longer than block_size")
        x = self.wte(patches).mean(dim=2)
        x = x + self.patch_pos(torch.arange(positions, device=patches.device))
        return self.dropout(x)

    def _global_hidden(self, patches: torch.Tensor) -> torch.Tensor:
        x = self._patch_embeddings(patches)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def _patch_logits(
        self, patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patches.shape[1] < 2:
            raise ValueError("need at least two patches")
        hidden = self._global_hidden(patches)
        # hidden[:, :-1] predicts the next patch (patches[:, 1:])
        context = hidden[:, :-1].unsqueeze(2)
        positions = torch.arange(
            patches.shape[2], device=patches.device
        )
        context = context + self.byte_pos(positions).view(1, 1, positions.numel(), self.cfg.n_embd)
        logits = self.byte_head(context)
        return logits, patches[:, 1:]

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        patch_size = self.cfg.patch_size
        if idx.shape[1] % patch_size != 0:
            raise ValueError("sequence length must be divisible by patch_size")
        if idx.shape[1] > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        patches = idx.view(idx.shape[0], -1, patch_size)
        logits, patch_targets = self._patch_logits(patches)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                patch_targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        patch_size = self.cfg.patch_size
        current = idx[:, -self.cfg.block_size :]
        if current.shape[1] < patch_size:
            pad = patch_size - current.shape[1]
            current = torch.nn.functional.pad(current, (0, pad))
        remainder = current.shape[1] % patch_size
        if remainder:
            current = torch.nn.functional.pad(
                current, (0, patch_size - remainder)
            )
        out = idx
        generated = 0
        while generated < max_new_tokens:
            if current.shape[1] > self.cfg.block_size:
                current = current[:, -self.cfg.block_size :]
                current = current[:, -(
                    current.shape[1] // patch_size
                ) * patch_size :]
            patches = current.view(1, -1, patch_size)
            hidden = self._global_hidden(patches)[:, -1]
            context = hidden.unsqueeze(1).unsqueeze(2)
            positions = torch.arange(patch_size, device=idx.device)
            context = context + self.byte_pos(positions).view(1, 1, positions.numel(), self.cfg.n_embd)
            logits = self.byte_head(context)[0] / temperature
            probabilities = F.softmax(logits, dim=-1)
            next_bytes = torch.multinomial(
                probabilities.reshape(-1, probabilities.size(-1)), 1
            ).view(1, patch_size)
            out = torch.cat([out, next_bytes], dim=1)
            current = torch.cat([current, next_bytes], dim=1)
            generated += patch_size
        return out[:, : idx.shape[1] + max_new_tokens]
