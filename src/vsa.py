"""Multi-scale vector-symbolic / holographic reservoir.

Characters and positions are bound into fixed complex phasors.  Several
log-spaced decays turn the bound stream into a multi-scale associative memory.
Only the readout is trained, so the core is a fixed random feature map; this is
a stronger, chunkwise version of the existing ``fsm-r`` reservoir, with an
optional nonlinear readout.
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
    sample_next_token,
)


@dataclass(frozen=True, slots=True)
class VSAConfig:
    vocab_size: int
    block_size: int = 128
    n_scales: int = 4
    feature_dim: int = 16
    decay_min: float = 0.5
    decay_max: float = 0.99
    readout_hidden: int = 64
    reservoir_seed: int = 1337
    chunk_size: int = 16
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_scales < 1:
            raise ValueError("n_scales must be positive")
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if not 0.0 < self.decay_min < self.decay_max <= 1.0:
            raise ValueError("decay_min/max must satisfy 0 < min < max <= 1")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")


class VSA(nn.Module):
    """Fixed multi-scale phasor memory with a trained readout."""

    arch = "vsa"

    def __init__(self, config: VSAConfig) -> None:
        super().__init__()
        self.cfg = config
        generator = torch.Generator().manual_seed(config.reservoir_seed)
        token_phase = torch.rand(
            config.vocab_size, config.feature_dim, generator=generator
        ) * (2.0 * math.pi)
        position_phase = torch.rand(
            config.block_size, config.feature_dim, generator=generator
        ) * (2.0 * math.pi)
        decays = torch.logspace(
            math.log10(config.decay_min),
            math.log10(config.decay_max),
            steps=config.n_scales,
        )
        self.register_buffer("token_phase", token_phase, persistent=False)
        self.register_buffer("position_phase", position_phase, persistent=False)
        self.register_buffer("decays", decays, persistent=False)

        feature_count = 2 * config.n_scales * config.feature_dim
        self.feature_norm = nn.LayerNorm(feature_count)
        if config.readout_hidden > 0:
            self.readout: nn.Module = nn.Sequential(
                nn.Linear(feature_count, config.readout_hidden, bias=config.bias),
                nn.GELU(),
                nn.Linear(
                    config.readout_hidden, config.vocab_size, bias=config.bias
                ),
            )
        else:
            self.readout = nn.Linear(
                feature_count, config.vocab_size, bias=config.bias
            )

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        hidden = self.cfg.readout_hidden
        readout = f"mlp{hidden}" if hidden > 0 else "linear"
        return (
            f"VSA {self.cfg.n_scales}scales/"
            f"{self.cfg.feature_dim}complex/{readout}"
        )

    def _decayed_sum(
        self, bound: torch.Tensor, decay: torch.Tensor
    ) -> torch.Tensor:
        """Return ``state_t = decay * state_{t-1} + bound_t`` for all ``t``."""
        batch, steps, features = bound.shape
        chunk = self.cfg.chunk_size
        pad = (-steps) % chunk
        if pad:
            bound = F.pad(bound, (0, 0, 0, pad))
        padded = steps + pad
        chunks = padded // chunk
        values = bound.view(batch, chunks, chunk, features)

        positions = torch.arange(chunk, device=bound.device, dtype=decay.dtype)
        difference = positions[:, None] - positions[None, :]
        safe_difference = difference.clamp(min=0)
        ratio = (
            torch.exp(safe_difference * torch.log(decay))
            * (difference >= 0)
        ).to(bound.dtype)
        carry_term = torch.exp((positions + 1) * torch.log(decay)).to(bound.dtype)

        carry = torch.zeros(batch, features, device=bound.device, dtype=bound.dtype)
        pieces: list[torch.Tensor] = []
        for index in range(chunks):
            local = torch.einsum("ts,bsf->btf", ratio, values[:, index])
            state = local + carry_term.view(1, chunk, 1) * carry[:, None, :]
            pieces.append(state)
            carry = state[:, -1, :]
        states = torch.stack(pieces, dim=1).view(batch, padded, features)
        return states[:, :steps]

    def _features(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        phase = self.token_phase[idx] + self.position_phase[:steps].unsqueeze(0)
        bound = torch.complex(torch.cos(phase), torch.sin(phase))
        states = [
            self._decayed_sum(bound, decay) for decay in self.decays
        ]
        stacked = torch.stack(states, dim=2)  # (B,T,S,F)
        return torch.cat([stacked.real, stacked.imag], dim=-1).reshape(
            idx.shape[0], steps, -1
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.feature_norm(self._features(idx))
        logits = self.readout(features)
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
