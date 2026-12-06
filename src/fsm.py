"""Fractal Synaptic Matrix operationalizations.

This module implements two small CPU-friendly interpretations of the
"Fractal Synaptic Matrix" idea:

- ``FSM`` (arch ``fsm-la``): a GPT-compatible stack whose softmax attention is
  replaced by a causal, multi-scale synaptic memory. The state matrix
  ``S_t = gamma S_{t-1} + v_t k_t^T`` is read by the query, and several
  log-spaced decays share the same projections. This is the parameter-matched
  architecture comparison against GPT.

- ``FSMReservoir`` (arch ``fsm-r``): fixed random holographic phasors plus a
  multi-scale decay, with only a linear readout trained. This is the
  paper-scale ~5k-trainable-parameter variant.

These are explicit, testable surrogates. The source paper does not provide
equations, code, or reproducible experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True, slots=True)
class FSMConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_scales: int = 4
    decay_min: float = 0.5
    decay_max: float = 0.99
    dropout: float = 0.0
    bias: bool = True
    use_pos_emb: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_scales < 1:
            raise ValueError("n_scales must be positive")
        if not 0.0 < self.decay_min < self.decay_max <= 1.0:
            raise ValueError("decay_min/max must satisfy 0 < min < max <= 1")


@dataclass(frozen=True, slots=True)
class ReservoirConfig:
    vocab_size: int
    block_size: int = 128
    n_scales: int = 4
    feature_dim: int = 8
    decay_min: float = 0.5
    decay_max: float = 0.99
    reservoir_seed: int = 1337
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_scales < 1:
            raise ValueError("n_scales must be positive")
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if not 0.0 < self.decay_min < self.decay_max <= 1.0:
            raise ValueError("decay_min/max must satisfy 0 < min < max <= 1")


class FSMFeedForward(nn.Module):
    def __init__(self, config: FSMConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class MultiScaleSynapticAttention(nn.Module):
    """Causal linear attention with multiple decay scales and shared synapses."""

    def __init__(self, config: FSMConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.n_scales = config.n_scales
        self.decay_min = config.decay_min
        self.decay_max = config.decay_max
        self.eps = 1e-6
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

        initial_decays = torch.logspace(
            math.log10(config.decay_min),
            math.log10(config.decay_max),
            steps=config.n_scales,
        )
        fraction = (initial_decays - config.decay_min) / (
            config.decay_max - config.decay_min
        )
        fraction = fraction.clamp(1e-4, 1.0 - 1e-4)
        self.decay_logits = nn.Parameter(torch.logit(fraction))
        self.scale_logits = nn.Parameter(torch.zeros(config.n_scales))

        positions = torch.arange(config.block_size)
        differences = (positions[:, None] - positions[None, :]).clamp(min=0)
        causal = torch.tril(
            torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        )
        self.register_buffer("differences", differences, persistent=False)
        self.register_buffer("causal", causal, persistent=False)

    def _decays(self) -> torch.Tensor:
        return self.decay_min + (self.decay_max - self.decay_min) * torch.sigmoid(
            self.decay_logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.differences.shape[0]:
            raise ValueError("sequence is longer than block_size")

        query, key, value = self.qkv(x).split(channels, dim=2)
        query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        # Non-negative ELU+1 features keep the linear-attention denominator
        # positive, unlike raw dot products with signed features.
        query = F.elu(query) + 1.0
        key = F.elu(key) + 1.0

        scores = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
        differences = self.differences[:steps, :steps]
        causal = self.causal[:steps, :steps]
        decay_weights = self._decays().view(
            self.n_scales, 1, 1
        ) ** differences.unsqueeze(0)
        decay_weights = decay_weights * causal.unsqueeze(0)

        weights = scores.unsqueeze(2) * decay_weights.view(
            1, 1, self.n_scales, steps, steps
        )
        denominator = weights.sum(dim=-1, keepdim=True) + self.eps
        output = torch.matmul(weights, value.unsqueeze(2)) / denominator
        output = output * torch.softmax(self.scale_logits, dim=0).view(
            1, 1, self.n_scales, 1, 1
        )
        output = output.sum(dim=2)
        output = output.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.dropout(self.proj(output))


class FSMBlock(nn.Module):
    def __init__(self, config: FSMConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = MultiScaleSynapticAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FSMFeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class FSM(nn.Module):
    arch = "fsm-la"

    def __init__(self, config: FSMConfig) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = (
            nn.Embedding(config.block_size, config.n_embd)
            if config.use_pos_emb
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([FSMBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * config.n_layer),
                )
        self.lm_head.weight = self.wte.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def describe(self) -> str:
        return (
            f"{self.cfg.n_layer}L/{self.cfg.n_head}H/{self.cfg.n_embd}d/"
            f"{self.cfg.n_scales}scales"
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(steps, device=idx.device)
            x = x + self.wpe(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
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
            logits = logits[:, -1, :] / temperature
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


class FSMReservoir(nn.Module):
    """Fixed holographic phasors with a trained linear readout."""

    arch = "fsm-r"

    def __init__(self, config: ReservoirConfig) -> None:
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
        positions = torch.arange(config.block_size)
        differences = (positions[:, None] - positions[None, :]).clamp(min=0)
        causal = torch.tril(
            torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        )
        decay_matrix = (
            decays.view(config.n_scales, 1, 1) ** differences.unsqueeze(0)
        ) * causal.unsqueeze(0)

        self.register_buffer("token_phase", token_phase, persistent=False)
        self.register_buffer("position_phase", position_phase, persistent=False)
        self.register_buffer("decay_matrix", decay_matrix, persistent=False)

        feature_count = 2 * config.n_scales * config.feature_dim
        self.readout = nn.Linear(feature_count, config.vocab_size, bias=config.bias)

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def describe(self) -> str:
        return f"{self.cfg.n_scales}scales/{self.cfg.feature_dim}complex/readout-only"

    def _features(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        phase = self.token_phase[idx] + self.position_phase[:steps].unsqueeze(0)
        bound = torch.exp(1j * phase)
        decay_matrix = self.decay_matrix[:, :steps, :steps]
        states = torch.stack(
            [torch.matmul(decay.to(bound.dtype), bound) for decay in decay_matrix],
            dim=1,
        )
        return torch.cat([states.real, states.imag], dim=-1).reshape(
            idx.shape[0], steps, -1
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.readout(self._features(idx))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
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
            logits = logits[:, -1, :] / temperature
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
