"""Parity harness for the alternative attention and decode paths.

The training code intentionally keeps one simple implementation per component:
GPT uses manual causal attention, FSM uses the quadratic form, and generation
re-runs a full forward pass for every token. This script checks that faster or
more standard implementations agree with those references on a tiny offline
dataset:

1. GPT manual attention vs ``torch.nn.functional.scaled_dot_product_attention``
   (SDPA) logits.
2. Quadratic FSM attention vs a chunkwise recurrent/quadratic FSM at several
   chunk sizes.
3. Cached incremental decode vs full-forward decode, for both GPT (KV cache)
   and FSM (recurrent state cache).

Everything runs in eval mode with dropout disabled, so the comparisons are
deterministic. The default dataset is a short built-in passage, making the
harness useful as an offline smoke test.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MethodType
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import nn

from src.fsm import FSM, FSMConfig
from src.pipeline import (
    Config,
    GPT,
    CharTokenizer,
    get_batch,
)
from src.runtime import configure_runtime, device_label, resolve_device

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_DIR = ROOT / "reports"

TINY_TEXT = (
    "Once upon a time, there was a little girl named Lily. "
    "She lived in a small house near the woods with her mother and father. "
    "One day, Lily found a shiny red ball under a big tree. "
    "She played with the ball until the sun went down. "
    "Then she went home, happy and tired.\n"
)


# ---------------------------------------------------------------------------
# Comparison reporting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Comparison:
    name: str
    shape: tuple[int, ...]
    max_abs: float
    mean_abs: float
    max_rel: float
    atol: float
    rtol: float
    passed: bool
    argmax_match: float | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "shape": list(self.shape),
            "max_abs": self.max_abs,
            "mean_abs": self.mean_abs,
            "max_rel": self.max_rel,
            "atol": self.atol,
            "rtol": self.rtol,
            "passed": self.passed,
        }
        if self.argmax_match is not None:
            payload["argmax_match"] = self.argmax_match
        return payload


def compare_tensors(
    name: str,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    atol: float,
    rtol: float,
    check_argmax: bool = False,
) -> Comparison:
    if reference.shape != candidate.shape:
        raise ValueError(
            f"{name}: shape mismatch {tuple(reference.shape)} vs "
            f"{tuple(candidate.shape)}"
        )
    reference = reference.detach()
    candidate = candidate.detach()
    difference = (candidate - reference).abs()
    max_abs = difference.max().item() if difference.numel() else 0.0
    mean_abs = difference.mean().item() if difference.numel() else 0.0
    denominator = reference.abs().clamp_min(1e-6)
    max_rel = (
        (difference / denominator).max().item() if difference.numel() else 0.0
    )
    passed = bool(torch.allclose(reference, candidate, atol=atol, rtol=rtol))
    argmax_match: float | None = None
    if check_argmax and reference.numel():
        matches = reference.argmax(dim=-1) == candidate.argmax(dim=-1)
        argmax_match = matches.float().mean().item()

    comparison = Comparison(
        name=name,
        shape=tuple(reference.shape),
        max_abs=max_abs,
        mean_abs=mean_abs,
        max_rel=max_rel,
        atol=atol,
        rtol=rtol,
        passed=passed,
        argmax_match=argmax_match,
    )
    status = "PASS" if passed else "FAIL"
    extra = ""
    if argmax_match is not None:
        extra = f" argmax={argmax_match * 100:.1f}%"
    print(
        f"[{status}] {name:<42} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e}{extra}",
        flush=True,
    )
    return comparison


# ---------------------------------------------------------------------------
# GPT: manual attention vs scaled_dot_product_attention
# ---------------------------------------------------------------------------


def sdpa_attention_forward(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:
    """Drop-in replacement for ``CausalSelfAttention.forward`` using SDPA."""
    batch, steps, channels = x.shape
    query, key, value = self.qkv(x).split(channels, dim=2)
    query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
    key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
    value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

    dropout_p = self.dropout if self.training else 0.0
    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=True,
        scale=self.head_dim**-0.5,
    )
    out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
    return self.proj(out)


@contextmanager
def patched_attention(
    model: nn.Module, forward: Any
) -> Iterator[None]:
    """Temporarily replace ``forward`` on every block's attention module."""
    saved: list[tuple[nn.Module, Any, bool]] = []
    try:
        for block in model.blocks:
            attention = block.attn
            had_instance_forward = "forward" in attention.__dict__
            saved.append((attention, attention.forward, had_instance_forward))
            attention.forward = MethodType(forward, attention)
        yield
    finally:
        for attention, original, had_instance_forward in saved:
            if had_instance_forward:
                attention.forward = original
            else:
                del attention.forward


# ---------------------------------------------------------------------------
# FSM: quadratic attention vs chunkwise attention
# ---------------------------------------------------------------------------


def fsm_attention_chunkwise(
    self: nn.Module, x: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Chunkwise form of ``MultiScaleSynapticAttention``.

    Each chunk is handled quadratically while the contribution from previous
    chunks is summarized by the recurrent state
    ``S = sum_i decay^(t-i) k_i v_i^T`` and ``z = sum_i decay^(t-i) k_i``.
    The orientation matches the quadratic path, which computes
    ``(q k^T) v``; it is ``k v^T`` rather than ``v k^T``.
    """
    batch, steps, channels = x.shape
    if steps > self.differences.shape[0]:
        raise ValueError("sequence is longer than block_size")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    query, key, value = self.qkv(x).split(channels, dim=2)
    query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
    key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
    value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

    score_scale = self.head_dim**-0.5
    query = (F.elu(query) + 1.0) * score_scale
    key = F.elu(key) + 1.0
    decays = self._decays()

    per_scale: list[torch.Tensor] = []
    for scale in range(self.n_scales):
        decay = decays[scale]
        state = x.new_zeros(
            batch, self.n_head, self.head_dim, self.head_dim
        )
        state_key = x.new_zeros(batch, self.n_head, self.head_dim)
        chunk_outputs: list[torch.Tensor] = []

        for start in range(0, steps, chunk_size):
            end = min(start + chunk_size, steps)
            local = end - start
            chunk_query = query[:, :, start:end, :]
            chunk_key = key[:, :, start:end, :]
            chunk_value = value[:, :, start:end, :]

            # Contribution from tokens before this chunk.
            cross_numerator = torch.matmul(chunk_query, state)
            cross_denominator = torch.matmul(
                chunk_query, state_key.unsqueeze(-1)
            ).squeeze(-1)
            positions = torch.arange(local, device=x.device, dtype=x.dtype)
            cross_decay = decay ** (positions + 1.0)
            cross_numerator = cross_numerator * cross_decay.view(1, 1, local, 1)
            cross_denominator = cross_denominator * cross_decay.view(1, 1, local)

            # Quadratic attention within the chunk.
            scores = torch.matmul(
                chunk_query, chunk_key.transpose(-2, -1)
            )
            indices = torch.arange(local, device=x.device)
            differences = (indices[:, None] - indices[None, :]).clamp(min=0)
            causal = indices[:, None] >= indices[None, :]
            intra_weights = scores * (decay**differences) * causal
            intra_numerator = torch.matmul(intra_weights, chunk_value)
            intra_denominator = intra_weights.sum(dim=-1)

            numerator = cross_numerator + intra_numerator
            denominator = cross_denominator + intra_denominator + self.eps
            chunk_outputs.append(numerator / denominator.unsqueeze(-1))

            # State after this chunk: S = decay^local S_prev
            #   + sum_j decay^(local-1-j) k_j v_j^T.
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
    scale_weights = torch.softmax(self.scale_logits, dim=0).view(1, 1, -1, 1, 1)
    output = (stacked * scale_weights).sum(dim=2)
    output = output.transpose(1, 2).contiguous().view(batch, steps, channels)
    return self.dropout(self.proj(output))


def make_chunkwise_forward(chunk_size: int) -> Any:
    def forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return fsm_attention_chunkwise(self, x, chunk_size)

    return forward


# ---------------------------------------------------------------------------
# Cached incremental decode
# ---------------------------------------------------------------------------


class GPTKVCache:
    def __init__(self, n_layer: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * n_layer
        self.values: list[torch.Tensor | None] = [None] * n_layer
        self.length = 0


def gpt_forward_cached(
    model: GPT, idx: torch.Tensor, cache: GPTKVCache
) -> torch.Tensor:
    """Forward ``idx`` tokens using a KV cache, returning their logits."""
    batch, steps = idx.shape
    start = cache.length
    total = start + steps
    if total > model.cfg.block_size:
        raise ValueError("sequence is longer than block_size")

    positions = torch.arange(start, total, device=idx.device)
    x = model.dropout(model.wte(idx) + model.wpe(positions))

    for layer, block in enumerate(model.blocks):
        attention = block.attn
        hidden = block.ln_1(x)
        query, key, value = attention.qkv(hidden).split(model.cfg.n_embd, dim=2)
        query = query.view(
            batch, steps, attention.n_head, attention.head_dim
        ).transpose(1, 2)
        key = key.view(
            batch, steps, attention.n_head, attention.head_dim
        ).transpose(1, 2)
        value = value.view(
            batch, steps, attention.n_head, attention.head_dim
        ).transpose(1, 2)

        previous_key = cache.keys[layer]
        if previous_key is not None:
            key = torch.cat((previous_key, key), dim=-2)
            assert cache.values[layer] is not None
            value = torch.cat((cache.values[layer], value), dim=-2)
        cache.keys[layer] = key
        cache.values[layer] = value

        scores = (query @ key.transpose(-2, -1)) * (attention.head_dim**-0.5)
        query_positions = torch.arange(start, total, device=idx.device)
        key_positions = torch.arange(total, device=idx.device)
        allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = scores.masked_fill(
            ~allowed.view(1, 1, steps, total), float("-inf")
        )
        probabilities = F.softmax(scores, dim=-1)
        out = probabilities @ value
        out = out.transpose(1, 2).contiguous().view(
            batch, steps, model.cfg.n_embd
        )
        x = x + attention.proj(out)
        x = x + block.mlp(block.ln_2(x))

    x = model.ln_f(x)
    logits = model.lm_head(x)
    cache.length = total
    return logits


class FSMCache:
    def __init__(self, model: FSM) -> None:
        self.states: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [
            [None for _ in range(block.attn.n_scales)]
            for block in model.blocks
        ]
        self.length = 0


def fsm_forward_cached(
    model: FSM, idx: torch.Tensor, cache: FSMCache
) -> torch.Tensor:
    """Forward ``idx`` tokens with recurrent FSM state, returning logits."""
    batch, steps = idx.shape
    start = cache.length
    total = start + steps
    if total > model.cfg.block_size:
        raise ValueError("sequence is longer than block_size")

    positions = torch.arange(start, total, device=idx.device)
    x = model.wte(idx)
    if model.wpe is not None:
        x = x + model.wpe(positions)
    x = model.dropout(x)

    outputs: list[torch.Tensor] = []
    for step in range(steps):
        token = x[:, step : step + 1, :]
        for layer, block in enumerate(model.blocks):
            attention = block.attn
            hidden = block.ln_1(token)
            query, key, value = attention.qkv(hidden).split(
                model.cfg.n_embd, dim=2
            )
            query = query.view(
                batch, 1, attention.n_head, attention.head_dim
            ).transpose(1, 2)
            key = key.view(
                batch, 1, attention.n_head, attention.head_dim
            ).transpose(1, 2)
            value = value.view(
                batch, 1, attention.n_head, attention.head_dim
            ).transpose(1, 2)
            query = (F.elu(query) + 1.0) * (attention.head_dim**-0.5)
            key = F.elu(key) + 1.0
            query_token = query[:, :, 0, :]
            key_token = key[:, :, 0, :]
            value_token = value[:, :, 0, :]

            decays = attention._decays()
            scale_outputs: list[torch.Tensor] = []
            for scale in range(attention.n_scales):
                decay = decays[scale]
                previous = cache.states[layer][scale]
                if previous is None:
                    previous_state = token.new_zeros(
                        batch,
                        attention.n_head,
                        attention.head_dim,
                        attention.head_dim,
                    )
                    previous_key = token.new_zeros(
                        batch, attention.n_head, attention.head_dim
                    )
                else:
                    previous_state, previous_key = previous
                state = (
                    decay * previous_state
                    + key_token.unsqueeze(-1) * value_token.unsqueeze(-2)
                )
                state_key = decay * previous_key + key_token
                numerator = torch.einsum(
                    "bhk,bhkv->bhv", query_token, state
                )
                denominator = torch.einsum(
                    "bhk,bhk->bh", query_token, state_key
                )
                scale_outputs.append(
                    numerator / (denominator.unsqueeze(-1) + attention.eps)
                )
                cache.states[layer][scale] = (state, state_key)

            stacked = torch.stack(scale_outputs, dim=1)
            weights = torch.softmax(attention.scale_logits, dim=0).view(
                1, -1, 1, 1
            )
            out = (stacked * weights).sum(dim=1)
            out = out.reshape(batch, 1, model.cfg.n_embd)
            token = token + attention.dropout(attention.proj(out))
            token = token + block.mlp(block.ln_2(token))
        token = model.ln_f(token)
        outputs.append(model.lm_head(token))

    cache.length = total
    return torch.cat(outputs, dim=1)


# ---------------------------------------------------------------------------
# Dataset and model construction
# ---------------------------------------------------------------------------


def load_text(data_path: Path | None, stories: int, max_chars: int) -> tuple[str, str]:
    if data_path is None:
        return TINY_TEXT, "builtin"
    if not data_path.exists():
        raise SystemExit(f"data file not found: {data_path}")
    text = data_path.read_text(encoding="utf-8", errors="ignore")
    if "<|endoftext|>" in text:
        parts = [part.strip() for part in text.split("<|endoftext|>") if part.strip()]
        text = "\n\n".join(parts[: max(1, stories)])
    else:
        text = text[:max_chars]
    return text, str(data_path)


def build_models(
    args: argparse.Namespace,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[GPT, FSM]:
    torch.manual_seed(args.seed)
    gpt = GPT(
        Config(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
        )
    )
    torch.manual_seed(args.seed)
    fsm = FSM(
        FSMConfig(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_scales=args.fsm_scales,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
        )
    )
    return gpt.to(device=device, dtype=dtype).eval(), fsm.to(
        device=device, dtype=dtype
    ).eval()


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=("gpt-sdpa", "fsm-chunkwise", "gpt-cache", "fsm-cache"),
        default=["gpt-sdpa", "fsm-chunkwise", "gpt-cache", "fsm-cache"],
        help="subset of parity checks to run",
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=16)
    parser.add_argument("--fsm-scales", type=int, default=3)
    parser.add_argument("--fsm-decay-min", type=float, default=0.5)
    parser.add_argument("--fsm-decay-max", type=float, default=0.99)
    parser.add_argument(
        "--chunk-sizes",
        nargs="+",
        type=int,
        default=[1, 4, 8, 0],
        help="FSM chunk sizes; 0 or > seq-len means full sequence",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
    )
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="optional text file; without it a tiny built-in passage is used",
    )
    parser.add_argument(
        "--stories",
        type=int,
        default=4,
        help="stories to keep when --data contains <|endoftext|> separators",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=4000,
        help="character cap for --data files without story separators",
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--no-report", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.batch < 1 or args.seq_len < 1:
        raise SystemExit("--batch and --seq-len must be positive")
    if args.block_size < args.seq_len:
        raise SystemExit("--block-size must be at least --seq-len")
    if args.n_embd % args.n_head != 0:
        raise SystemExit("--n-embd must be divisible by --n-head")
    if args.threads < 0:
        raise SystemExit("--threads must be non-negative (0 means auto)")

    started = time.perf_counter()
    device = resolve_device(args.device)
    configure_runtime(args.seed, args.threads, device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    if args.atol is None:
        args.atol = 1e-10 if dtype == torch.float64 else 1e-5
    if args.rtol is None:
        args.rtol = 1e-8 if dtype == torch.float64 else 1e-4

    text, source = load_text(args.data, args.stories, args.max_chars)
    minimum_chars = args.seq_len + 1
    if len(text) < minimum_chars:
        raise SystemExit(
            f"text is too short ({len(text)} chars) for --seq-len "
            f"{args.seq_len}; need at least {minimum_chars}"
        )
    tokenizer = CharTokenizer.from_text(text)
    data = tokenizer.encode(text).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    idx, _ = get_batch(data, args.batch, args.seq_len, generator)

    gpt, fsm = build_models(args, len(tokenizer.stoi), device, dtype)

    print(
        f"parity: device {device_label(device)} | dtype {args.dtype} | "
        f"seed {args.seed} | torch {torch.__version__}",
        flush=True,
    )
    print(
        f"data: {source} | {len(text):,} chars | vocab {len(tokenizer.stoi)} | "
        f"batch {args.batch} | seq {args.seq_len}",
        flush=True,
    )
    print(
        f"gpt: {gpt.describe()} | {gpt.num_parameters():,} params | "
        f"fsm: {fsm.describe()} | {fsm.num_parameters():,} params",
        flush=True,
    )

    comparisons: list[Comparison] = []
    with torch.no_grad():
        if "gpt-sdpa" in args.checks:
            manual_logits, _ = gpt(idx)
            with patched_attention(gpt, sdpa_attention_forward):
                sdpa_logits, _ = gpt(idx)
            comparisons.append(
                compare_tensors(
                    "gpt manual vs sdpa logits",
                    manual_logits,
                    sdpa_logits,
                    args.atol,
                    args.rtol,
                    check_argmax=True,
                )
            )

        if "fsm-chunkwise" in args.checks:
            quadratic_logits, _ = fsm(idx)
            seen: set[int] = set()
            for requested in args.chunk_sizes:
                chunk_size = args.seq_len if requested <= 0 else min(
                    requested, args.seq_len
                )
                if chunk_size in seen:
                    continue
                seen.add(chunk_size)
                label = (
                    "full"
                    if chunk_size == args.seq_len
                    else str(chunk_size)
                )
                with patched_attention(
                    fsm, make_chunkwise_forward(chunk_size)
                ):
                    chunkwise_logits, _ = fsm(idx)
                comparisons.append(
                    compare_tensors(
                        f"fsm quadratic vs chunkwise logits (chunk={label})",
                        quadratic_logits,
                        chunkwise_logits,
                        args.atol,
                        args.rtol,
                        check_argmax=True,
                    )
                )

        if "gpt-cache" in args.checks:
            full_logits, _ = gpt(idx)
            cache = GPTKVCache(len(gpt.blocks))
            cached_steps = [
                gpt_forward_cached(gpt, idx[:, step : step + 1], cache)
                for step in range(idx.shape[1])
            ]
            comparisons.append(
                compare_tensors(
                    "gpt cached vs full-forward logits",
                    full_logits,
                    torch.cat(cached_steps, dim=1),
                    args.atol,
                    args.rtol,
                    check_argmax=True,
                )
            )

        if "fsm-cache" in args.checks:
            full_logits, _ = fsm(idx)
            cache = FSMCache(fsm)
            cached_steps = [
                fsm_forward_cached(fsm, idx[:, step : step + 1], cache)
                for step in range(idx.shape[1])
            ]
            comparisons.append(
                compare_tensors(
                    "fsm cached vs full-forward logits",
                    full_logits,
                    torch.cat(cached_steps, dim=1),
                    args.atol,
                    args.rtol,
                    check_argmax=True,
                )
            )

    passed = sum(1 for comparison in comparisons if comparison.passed)
    total = len(comparisons)
    elapsed = time.perf_counter() - started
    print(
        f"\nsummary: {passed}/{total} parity checks passed in {elapsed:.2f}s",
        flush=True,
    )

    report = {
        "schema_version": 1,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": elapsed,
        "device": device_label(device),
        "dtype": args.dtype,
        "seed": args.seed,
        "data": {
            "source": source,
            "chars": len(text),
            "vocab_size": len(tokenizer.stoi),
            "batch": args.batch,
            "seq_len": args.seq_len,
        },
        "config": {
            "block_size": args.block_size,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "fsm_scales": args.fsm_scales,
            "fsm_decay_min": args.fsm_decay_min,
            "fsm_decay_max": args.fsm_decay_max,
        },
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "comparisons": [comparison.as_dict() for comparison in comparisons],
        "all_passed": passed == total,
    }

    if not args.no_report:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone()
        json_path = args.report_dir / f"parity_{timestamp:%Y%m%d-%H%M%S}.json"
        md_path = json_path.with_suffix(".md")
        json_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        write_markdown(md_path, report)
        print(f"report: {json_path}", flush=True)
        print(f"table:  {md_path}", flush=True)

    return 0 if passed == total else 1


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Attention and decode parity",
        "",
        f"Generated: {report['timestamp']}",
        "",
        f"Device: `{report['device']}` · dtype `{report['dtype']}` · "
        f"seed {report['seed']}",
        "",
        f"Data: `{report['data']['source']}` · "
        f"{report['data']['chars']:,} chars · "
        f"vocab {report['data']['vocab_size']} · "
        f"batch {report['data']['batch']} · seq {report['data']['seq_len']}",
        "",
        "| check | shape | max abs | max rel | argmax | result |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for comparison in report["comparisons"]:
        argmax = comparison.get("argmax_match")
        argmax_text = f"{argmax * 100:.1f}%" if argmax is not None else "-"
        result = "pass" if comparison["passed"] else "**fail**"
        lines.append(
            f"| {comparison['name']} | "
            f"{' × '.join(str(dim) for dim in comparison['shape'])} | "
            f"{comparison['max_abs']:.3e} | "
            f"{comparison['max_rel']:.3e} | {argmax_text} | {result} |"
        )
    lines.extend(
        [
            "",
            f"Tolerances: atol `{report['tolerances']['atol']}`, "
            f"rtol `{report['tolerances']['rtol']}`.",
            "",
            f"Overall: {'pass' if report['all_passed'] else '**fail**'} "
            f"in {report['elapsed_s']:.2f}s.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
