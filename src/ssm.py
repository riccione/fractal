"""Attention-free recurrent sequence models: a diagonal LRU and a gated linear
attention (GLA) block.

Both models train in parallel with a chunkwise scan and decode with an O(1)
per-token recurrent state.  They are intentionally small, dependency-free
PyTorch implementations meant for the 0.2M-parameter TinyStories harness, not
optimized kernels.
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


@dataclass(frozen=True, slots=True)
class SSMConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_embd: int = 64
    expand: int = 2
    chunk_size: int = 16
    dropout: float = 0.0
    bias: bool = True
    kind: str = "lru"

    def __post_init__(self) -> None:
        if self.kind not in ("lru", "gla"):
            raise ValueError("kind must be 'lru' or 'gla'")
        if self.expand < 1:
            raise ValueError("expand must be positive")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")


class LRUBlock(nn.Module):
    """Diagonal linear recurrent unit with a real, learnable decay."""

    def __init__(self, config: SSMConfig) -> None:
        super().__init__()
        inner = config.expand * config.n_embd
        self.inner = inner
        self.chunk_size = config.chunk_size
        self.in_proj = nn.Linear(config.n_embd, inner, bias=config.bias)
        self.skip_proj = nn.Linear(config.n_embd, inner, bias=config.bias)
        self.gate_proj = nn.Linear(config.n_embd, inner, bias=config.bias)
        self.out_proj = nn.Linear(inner, config.n_embd, bias=config.bias)

        initial = torch.logspace(
            math.log10(0.5), math.log10(0.999), steps=inner
        )
        fraction = ((initial - 0.5) / 0.499).clamp(1e-4, 1.0 - 1e-4)
        self.decay_logit = nn.Parameter(torch.logit(fraction))

    def _decay(self) -> torch.Tensor:
        return 0.5 + 0.499 * torch.sigmoid(self.decay_logit)

    def _scan(self, drive: torch.Tensor) -> torch.Tensor:
        batch, steps, inner = drive.shape
        chunk = self.chunk_size
        pad = (-steps) % chunk
        if pad:
            drive = F.pad(drive, (0, 0, 0, pad))
        padded = steps + pad
        chunks = padded // chunk
        x = drive.view(batch, chunks, chunk, inner)

        decay = self._decay()
        log_decay = torch.log(decay)
        positions = torch.arange(chunk, device=drive.device, dtype=drive.dtype)
        log_a = positions.view(chunk, 1) * log_decay.view(1, inner)
        a = torch.exp(log_a) * decay.view(1, inner)  # decay^(t + 1)
        difference = positions[:, None] - positions[None, :]
        safe_difference = difference.clamp(min=0)
        ratio = torch.exp(
            safe_difference.view(chunk, chunk, 1) * log_decay.view(1, 1, inner)
        )
        ratio = ratio * (difference >= 0).view(chunk, chunk, 1)
        local = torch.einsum("tsi,bnsi->bnti", ratio, x)

        carry = drive.new_zeros(batch, inner)
        pieces: list[torch.Tensor] = []
        for index in range(chunks):
            state = local[:, index] + a * carry[:, None, :]
            pieces.append(state)
            carry = state[:, -1, :]
        states = torch.stack(pieces, dim=1).view(batch, padded, inner)
        return states[:, :steps]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drive = self.in_proj(x)
        skip = self.skip_proj(x)
        gate = F.silu(self.gate_proj(x))
        state = self._scan(drive)
        return self.out_proj(state * gate + skip)

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.inner, device=device)

    def step(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drive = self.in_proj(x)[:, 0]
        skip = self.skip_proj(x)[:, 0]
        gate = F.silu(self.gate_proj(x)[:, 0])
        state = self._decay() * state + drive
        return self.out_proj(state * gate + skip).unsqueeze(1), state


class GLABlock(nn.Module):
    """Gated linear attention with input-dependent, per-channel decay.

    The recurrence is ``h_t = a_t * h_{t-1} + b_t``.  Training uses a chunkwise
    scan whose intra-chunk operator is the lower-triangular matrix
    ``exp(logA_t - logA_s)`` for ``s <= t``; because ``a_t < 1`` every ratio is
    bounded by one, so this form is numerically stable without division.
    """

    def __init__(self, config: SSMConfig) -> None:
        super().__init__()
        inner = config.expand * config.n_embd
        self.inner = inner
        self.chunk_size = config.chunk_size
        self.proj = nn.Linear(config.n_embd, 4 * inner, bias=config.bias)
        self.out_proj = nn.Linear(inner, config.n_embd, bias=config.bias)

    def _project(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_pre, drive, gate, skip = self.proj(x).split(self.inner, dim=2)
        decay = torch.sigmoid(a_pre).clamp(min=1e-3, max=1.0 - 1e-4)
        return torch.log(decay), drive, gate, skip

    def _scan(
        self, log_decay: torch.Tensor, drive: torch.Tensor
    ) -> torch.Tensor:
        batch, steps, inner = drive.shape
        chunk = self.chunk_size
        pad = (-steps) % chunk
        if pad:
            log_decay = F.pad(log_decay, (0, 0, 0, pad))
            drive = F.pad(drive, (0, 0, 0, pad))
        padded = steps + pad
        chunks = padded // chunk
        log_chunks = log_decay.view(batch, chunks, chunk, inner)
        drive_chunks = drive.view(batch, chunks, chunk, inner)
        positions = torch.arange(chunk, device=drive.device)
        causal = (positions[:, None] - positions[None, :]) >= 0

        carry = drive.new_zeros(batch, inner)
        pieces: list[torch.Tensor] = []
        for index in range(chunks):
            log_prefix = torch.cumsum(log_chunks[:, index], dim=1)  # (B,C,I)
            differences = (
                log_prefix[:, :, None, :] - log_prefix[:, None, :, :]
            )
            ratios = (
                torch.exp(differences.clamp(max=0))
                * causal.view(1, chunk, chunk, 1)
            )
            local = torch.einsum(
                "btsi,bsi->bti", ratios, drive_chunks[:, index]
            )
            state = local + torch.exp(log_prefix) * carry[:, None, :]
            pieces.append(state)
            carry = state[:, -1, :]
        states = torch.stack(pieces, dim=1).view(batch, padded, inner)
        return states[:, :steps]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_decay, drive, gate, skip = self._project(x)
        state = self._scan(log_decay, drive)
        return self.out_proj(state * gate + skip)

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.inner, device=device)

    def step(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_decay, drive, gate, skip = self._project(x)
        state = torch.exp(log_decay[:, 0]) * state + drive[:, 0]
        return (
            self.out_proj(state * gate[:, 0] + skip[:, 0]).unsqueeze(1),
            state,
        )


class SSM(nn.Module):
    """A decoder-only stack of LRU or GLA blocks."""

    def __init__(self, config: SSMConfig) -> None:
        super().__init__()
        self.cfg = config
        self.arch = config.kind
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        block_type = LRUBlock if config.kind == "lru" else GLABlock
        self.blocks = nn.ModuleList(
            [block_type(config) for _ in range(config.n_layer)]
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
            f"{self.cfg.kind.upper()} {self.cfg.n_layer}L/"
            f"{self.cfg.n_embd}d/x{self.cfg.expand}/C{self.cfg.chunk_size}"
        )

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        return self.dropout(self.wte(idx))

    def embed_bags(self, bags: torch.Tensor) -> torch.Tensor:
        _, positions, _ = bags.shape
        if positions > self.cfg.block_size:
            raise ValueError("bag sequence is longer than block_size")
        return self.dropout(self.wte(bags).mean(dim=2))

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return self.lm_head(self.ln_f(x))

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.forward_embeddings(self.embed_tokens(idx))
        loss = None
        if targets is not None:
            loss = causal_lm_loss(logits, targets)
        return logits, loss

    def _step(
        self, idx: torch.Tensor, states: list[torch.Tensor | None]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.wte(idx)
        next_states: list[torch.Tensor] = []
        for block, state in zip(self.blocks, states):
            if state is None:
                state = block.init_state(idx.shape[0], idx.device)
            out, state = block.step(x, state)
            x = x + out
            next_states.append(state)
        return self.lm_head(self.ln_f(x)), next_states

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        states: list[torch.Tensor | None] = [None] * len(self.blocks)
        logits = None
        for position in range(idx.shape[1]):
            logits, states = self._step(idx[:, position : position + 1], states)
        if logits is None:
            raise ValueError("prompt must not be empty")
        out = idx
        for _ in range(max_new_tokens):
            token = sample_next_token(logits[:, -1, :], temperature)
            out = torch.cat([out, token], dim=1)
            logits, states = self._step(token, states)
        return out
