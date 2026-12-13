"""Hybrid stacks that interleave GPT softmax attention and FSM linear attention.

The layer pattern is a repeating ``gpt:fsm`` ratio such as ``1:1`` (alternating)
or ``1:3`` (one GPT layer followed by three FSM layers). All non-attention
components remain identical across layers, so a hybrid is parameter-matched
with GPT and FSM-LA for the same width and depth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.cache import generate_with_cache
from src.fsm import FSMBlock
from src.pipeline import Block


@dataclass(frozen=True, slots=True)
class HybridConfig:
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
    pattern: str = "1:1"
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
        parse_pattern(self.pattern, self.n_layer)


def parse_pattern(pattern: str, n_layer: int) -> list[str]:
    """Expand a ratio such as ``1:3`` into per-layer mixer kinds."""
    if ":" in pattern:
        parts = pattern.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid hybrid pattern: {pattern!r}")
        try:
            gpt_layers = int(parts[0])
            fsm_layers = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid hybrid pattern: {pattern!r}") from exc
        if gpt_layers < 0 or fsm_layers < 0 or gpt_layers + fsm_layers == 0:
            raise ValueError(f"invalid hybrid pattern: {pattern!r}")
        base = ["gpt"] * gpt_layers + ["fsm"] * fsm_layers
    else:
        base = [part.strip().lower() for part in pattern.split(",") if part.strip()]
        if not base or any(part not in ("gpt", "fsm") for part in base):
            raise ValueError(f"invalid hybrid pattern: {pattern!r}")

    return [base[index % len(base)] for index in range(n_layer)]


class Hybrid(nn.Module):
    arch = "gpt-hybrid"

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.cfg = config
        self.mixer_kinds = parse_pattern(config.pattern, config.n_layer)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = (
            nn.Embedding(config.block_size, config.n_embd)
            if config.use_pos_emb
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                Block(config) if kind == "gpt" else FSMBlock(config)
                for kind in self.mixer_kinds
            ]
        )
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
            f"{self.cfg.n_scales}scales/{self.cfg.pattern}"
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
