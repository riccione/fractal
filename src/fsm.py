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

from src.cache import full_forward_generate, generate_with_cache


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
    attn_impl: str = "chunkwise"
    chunk_size: int = 64

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_scales < 1:
            raise ValueError("n_scales must be positive")
        if not 0.0 < self.decay_min < self.decay_max <= 1.0:
            raise ValueError("decay_min/max must satisfy 0 < min < max <= 1")
        if self.attn_impl not in ("chunkwise", "quadratic"):
            raise ValueError("attn_impl must be 'chunkwise' or 'quadratic'")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")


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
    feature_impl: str = "scan"
    feature_chunk_size: int = 128

    def __post_init__(self) -> None:
        if self.n_scales < 1:
            raise ValueError("n_scales must be positive")
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if not 0.0 < self.decay_min < self.decay_max <= 1.0:
            raise ValueError("decay_min/max must satisfy 0 < min < max <= 1")
        if self.feature_impl not in ("scan", "matmul"):
            raise ValueError("feature_impl must be 'scan' or 'matmul'")
        if self.feature_chunk_size < 1:
            raise ValueError("feature_chunk_size must be positive")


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
        self.attn_impl = config.attn_impl
        self.chunk_size = config.chunk_size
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
        if self.attn_impl == "quadratic":
            return self._forward_quadratic(x)
        return self._forward_chunkwise(x)

    def _forward_quadratic(self, x: torch.Tensor) -> torch.Tensor:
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

    def _forward_chunkwise(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.differences.shape[0]:
            raise ValueError("sequence is longer than block_size")

        query, key, value = self.qkv(x).split(channels, dim=2)
        query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        score_scale = self.head_dim**-0.5
        query = (F.elu(query) + 1.0) * score_scale
        key = F.elu(key) + 1.0
        decays = self._decays()

        per_scale: list[torch.Tensor] = []
        for scale_index in range(self.n_scales):
            decay = decays[scale_index]
            state = x.new_zeros(
                batch, self.n_head, self.head_dim, self.head_dim
            )
            state_key = x.new_zeros(batch, self.n_head, self.head_dim)
            chunk_outputs: list[torch.Tensor] = []

            for start in range(0, steps, self.chunk_size):
                end = min(start + self.chunk_size, steps)
                local = end - start
                chunk_query = query[:, :, start:end, :]
                chunk_key = key[:, :, start:end, :]
                chunk_value = value[:, :, start:end, :]

                cross_numerator = torch.matmul(chunk_query, state)
                cross_denominator = torch.matmul(
                    chunk_query, state_key.unsqueeze(-1)
                ).squeeze(-1)
                positions = torch.arange(
                    local, device=x.device, dtype=x.dtype
                )
                cross_decay = decay ** (positions + 1.0)
                cross_numerator = cross_numerator * cross_decay.view(
                    1, 1, local, 1
                )
                cross_denominator = cross_denominator * cross_decay.view(
                    1, 1, local
                )

                scores = torch.matmul(
                    chunk_query, chunk_key.transpose(-2, -1)
                )
                indices = torch.arange(local, device=x.device)
                differences = (
                    indices[:, None] - indices[None, :]
                ).clamp(min=0)
                causal = indices[:, None] >= indices[None, :]
                intra_weights = scores * (decay**differences) * causal
                intra_numerator = torch.matmul(intra_weights, chunk_value)
                intra_denominator = intra_weights.sum(dim=-1)

                numerator = cross_numerator + intra_numerator
                denominator = cross_denominator + intra_denominator + self.eps
                chunk_outputs.append(
                    numerator / denominator.unsqueeze(-1)
                )

                state_decay = decay ** (local - 1 - indices)
                state_decay_view = state_decay.view(1, 1, local, 1)
                state = (decay**local) * state + torch.einsum(
                    "bhck,bhcv->bhkv",
                    chunk_key * state_decay_view,
                    chunk_value,
                )
                state_key = (
                    (decay**local) * state_key
                    + (chunk_key * state_decay_view).sum(dim=-2)
                )

            per_scale.append(torch.cat(chunk_outputs, dim=-2))

        stacked = torch.stack(per_scale, dim=2)
        scale_weights = torch.softmax(self.scale_logits, dim=0).view(
            1, 1, -1, 1, 1
        )
        output = (stacked * scale_weights).sum(dim=2)
        output = output.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.dropout(self.proj(output))


class FSMBlock(nn.Module):
    mixer_kind = "fsm"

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

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(steps, device=idx.device)
            x = x + self.wpe(positions)
        return self.dropout(x)

    def embed_bags(self, bags: torch.Tensor) -> torch.Tensor:
        _, positions, _ = bags.shape
        if positions > self.cfg.block_size:
            raise ValueError("bag sequence is longer than block_size")
        x = self.wte(bags).mean(dim=2)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(positions, device=bags.device))
        return self.dropout(x)

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.forward_embeddings(self.embed_tokens(idx))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        return generate_with_cache(self, idx, max_new_tokens, temperature)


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
        self.register_buffer("decays", decays, persistent=False)

        feature_count = 2 * config.n_scales * config.feature_dim
        self.readout = nn.Linear(feature_count, config.vocab_size, bias=config.bias)

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def describe(self) -> str:
        return f"{self.cfg.n_scales}scales/{self.cfg.feature_dim}complex/readout-only"

    def _features(self, idx: torch.Tensor) -> torch.Tensor:
        if self.cfg.feature_impl == "matmul":
            return self._features_matmul(idx)
        return self._features_scan(idx)

    def _features_matmul(self, idx: torch.Tensor) -> torch.Tensor:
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

    def _features_scan(self, idx: torch.Tensor) -> torch.Tensor:
        """Chunked linear scan, equivalent to the full decay matrix product."""
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        phase = self.token_phase[idx] + self.position_phase[:steps].unsqueeze(0)
        bound = torch.exp(1j * phase)
        chunk_size = min(self.cfg.feature_chunk_size, steps)
        per_scale: list[torch.Tensor] = []
        for scale_index in range(self.cfg.n_scales):
            decay = self.decays[scale_index]
            state = torch.zeros(
                idx.shape[0],
                self.cfg.feature_dim,
                dtype=bound.dtype,
                device=idx.device,
            )
            chunk_outputs: list[torch.Tensor] = []
            for start in range(0, steps, chunk_size):
                end = min(start + chunk_size, steps)
                local = end - start
                chunk_bound = bound[:, start:end, :]
                positions = torch.arange(
                    local, device=idx.device, dtype=bound.real.dtype
                )
                cross = state.unsqueeze(1) * (decay ** (positions + 1.0)).view(
                    1, local, 1
                )
                intra = torch.matmul(
                    self.decay_matrix[scale_index, start:end, start:end].to(
                        bound.dtype
                    ),
                    chunk_bound,
                )
                chunk_outputs.append(cross + intra)
                state_decay = decay ** (local - 1 - positions)
                state = (decay**local) * state + (
                    chunk_bound * state_decay.view(1, local, 1)
                ).sum(dim=1)
            per_scale.append(torch.cat(chunk_outputs, dim=1))
        states = torch.stack(per_scale, dim=1)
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
        return full_forward_generate(self, idx, max_new_tokens, temperature)
