"""Incremental decode caches shared by GPT, FSM, and hybrid models.

The caches are exact: each step computes the same logits as a full forward pass
over the prefix. They are only used in eval mode, where dropout is disabled.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class KVEntry:
    """Key/value tensors for one GPT attention layer."""

    __slots__ = ("key", "value")

    def __init__(self) -> None:
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None


class FSMEntry:
    """Recurrent state for one FSM attention layer."""

    __slots__ = ("states",)

    def __init__(self, n_scales: int) -> None:
        self.states: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(n_scales)
        ]


class ModelCache:
    """Per-layer cache entries plus the number of tokens consumed."""

    def __init__(self, model: nn.Module) -> None:
        self.entries: list[KVEntry | FSMEntry] = []
        for block in model.blocks:
            kind = getattr(block, "mixer_kind", "gpt")
            if kind == "gpt":
                self.entries.append(KVEntry())
            elif kind == "fsm":
                self.entries.append(FSMEntry(block.attn.n_scales))
            else:
                raise ValueError(f"unknown mixer kind: {kind}")
        self.length = 0


def gpt_attention_cached(
    attention: nn.Module,
    x: torch.Tensor,
    entry: KVEntry,
    start: int,
    total: int,
) -> torch.Tensor:
    """Cached causal attention for GPT-style layers."""
    batch, steps, channels = x.shape
    query, key, value = attention.qkv(x).split(channels, dim=2)
    query = query.view(batch, steps, attention.n_head, attention.head_dim)
    key = key.view(batch, steps, attention.n_head, attention.head_dim)
    value = value.view(batch, steps, attention.n_head, attention.head_dim)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    if entry.key is not None:
        key = torch.cat((entry.key, key), dim=-2)
        assert entry.value is not None
        value = torch.cat((entry.value, value), dim=-2)
    entry.key = key
    entry.value = value

    scores = (query @ key.transpose(-2, -1)) * (attention.head_dim**-0.5)
    query_positions = torch.arange(start, total, device=x.device)
    key_positions = torch.arange(total, device=x.device)
    allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    scores = scores.masked_fill(
        ~allowed.view(1, 1, steps, total), float("-inf")
    )
    probabilities = F.softmax(scores, dim=-1)
    probabilities = F.dropout(
        probabilities, p=attention.dropout, training=attention.training
    )
    out = probabilities @ value
    out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
    return attention.proj(out)


def fsm_attention_cached(
    attention: nn.Module,
    x: torch.Tensor,
    entry: FSMEntry,
) -> torch.Tensor:
    """Cached recurrent attention for FSM layers."""
    batch, steps, channels = x.shape
    query, key, value = attention.qkv(x).split(channels, dim=2)
    query = query.view(batch, steps, attention.n_head, attention.head_dim)
    key = key.view(batch, steps, attention.n_head, attention.head_dim)
    value = value.view(batch, steps, attention.n_head, attention.head_dim)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    query = (F.elu(query) + 1.0) * (attention.head_dim**-0.5)
    key = F.elu(key) + 1.0
    decays = attention._decays()
    outputs: list[torch.Tensor] = []

    for step in range(steps):
        query_token = query[:, :, step, :]
        key_token = key[:, :, step, :]
        value_token = value[:, :, step, :]
        scale_outputs: list[torch.Tensor] = []
        for scale in range(attention.n_scales):
            decay = decays[scale]
            previous = entry.states[scale]
            if previous is None:
                previous_state = x.new_zeros(
                    batch,
                    attention.n_head,
                    attention.head_dim,
                    attention.head_dim,
                )
                previous_key = x.new_zeros(
                    batch, attention.n_head, attention.head_dim
                )
            else:
                previous_state, previous_key = previous
            state = (
                decay * previous_state
                + key_token.unsqueeze(-1) * value_token.unsqueeze(-2)
            )
            state_key = decay * previous_key + key_token
            numerator = torch.einsum("bhk,bhkv->bhv", query_token, state)
            denominator = torch.einsum("bhk,bhk->bh", query_token, state_key)
            scale_outputs.append(
                numerator / (denominator.unsqueeze(-1) + attention.eps)
            )
            entry.states[scale] = (state, state_key)

        stacked = torch.stack(scale_outputs, dim=1)
        weights = torch.softmax(attention.scale_logits, dim=0).view(1, -1, 1, 1)
        outputs.append((stacked * weights).sum(dim=1))

    out = torch.stack(outputs, dim=2)
    out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
    return attention.dropout(attention.proj(out))


def cached_forward(
    model: nn.Module, idx: torch.Tensor, cache: ModelCache
) -> torch.Tensor:
    """Forward ``idx`` tokens using ``cache``, returning their logits."""
    batch, steps = idx.shape
    start = cache.length
    total = start + steps
    if total > model.cfg.block_size:
        raise ValueError("sequence is longer than block_size")

    positions = torch.arange(start, total, device=idx.device)
    x = model.wte(idx)
    if getattr(model, "wpe", None) is not None:
        x = x + model.wpe(positions)
    x = model.dropout(x)

    for layer, block in enumerate(model.blocks):
        hidden = block.ln_1(x)
        kind = getattr(block, "mixer_kind", "gpt")
        if kind == "gpt":
            mixer = gpt_attention_cached(
                block.attn, hidden, cache.entries[layer], start, total
            )
        elif kind == "fsm":
            mixer = fsm_attention_cached(
                block.attn, hidden, cache.entries[layer]
            )
        else:
            raise ValueError(f"unknown mixer kind: {kind}")
        x = x + mixer
        x = x + block.mlp(block.ln_2(x))

    x = model.ln_f(x)
    logits = model.lm_head(x)
    cache.length = total
    return logits


def full_forward_generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
) -> torch.Tensor:
    """Reference generation that recomputes the full window every token."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
    return idx


def generate_with_cache(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
) -> torch.Tensor:
    """Generate with KV/FSM caches, falling back when the window slides.

    With learned absolute position embeddings, sliding the context window
    changes every token's position. The cached path therefore falls back to the
    full-forward reference when the prompt plus new tokens would exceed the
    context window.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    prompt = idx[:, -model.cfg.block_size :]
    if prompt.shape[1] + max_new_tokens > model.cfg.block_size:
        return full_forward_generate(model, idx, max_new_tokens, temperature)

    cache = ModelCache(model)
    logits = cached_forward(model, prompt, cache)
    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :] / temperature
        probabilities = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
        logits = cached_forward(model, next_token, cache)
    return idx
