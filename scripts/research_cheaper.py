"""Tiny screening harness for cheaper-and-smarter training ideas.

Runs matched GPT-shaped experiments on the cached TinyStories slice:
baseline AdamW, Muon-style orthogonalized updates, value-residual attention,
an n-gram logit prior with annealing, and EMA weight averaging.  Writes a JSON
and Markdown report under reports/.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.fractal import FractalConfig, FractalHierarchy
from src.fsm import FSM, FSMConfig
from src.local_gpt import LocalConfig, LocalGPT
from src.local_ssm import LocalSSM, LocalSSMConfig
from src.nca import NCA, NCAConfig
from src.optim import build_muon_optimizers
from src.pipeline import (
    GPT,
    ROOT,
    Config,
    extract_stories,
    fetch_slice,
    join_stories,
    split_stories,
)
from src.prior import NgramPrior
from src.runtime import configure_runtime, resolve_device
from src.ssm import SSM, SSMConfig
from src.tokenizer import CharTokenizer
from src.value_residual import ValueResidualConfig, ValueResidualGPT

DEFAULT_REPORT_DIR = ROOT / "reports"
DEFAULT_STORIES = 260
DEFAULT_STEPS = 150
DEFAULT_BATCH = 8
DEFAULT_BLOCK = 128
DEFAULT_EVAL_BATCHES = 5
DEFAULT_TEST_STORIES = 100

VARIANTS: dict[str, dict[str, Any]] = {
    "gpt": {"model": "gpt"},
    "gpt-ema95": {"model": "gpt", "ema": 0.95},
    "gpt-ema99": {"model": "gpt", "ema": 0.99},
    "muon-lr01": {"model": "gpt", "optimizer": "muon", "muon_lr": 0.01},
    "muon-lr02": {"model": "gpt", "optimizer": "muon", "muon_lr": 0.02},
    "muon-lr05": {"model": "gpt", "optimizer": "muon", "muon_lr": 0.05},
    "muon-nest-lr02": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.02,
        "nesterov": True,
    },
    "muon-lr02-adam1e3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.02,
        "adam_lr": 1e-3,
    },
    "value-res": {"model": "value-residual", "mode": "residual"},
    "value-shared": {"model": "value-residual", "mode": "shared"},
    "prior-fixed": {"model": "gpt", "prior": "fixed", "prior_alpha": 1.0},
    "prior-half": {"model": "gpt", "prior": "fixed", "prior_alpha": 0.5},
    "prior-anneal": {"model": "gpt", "prior": "anneal"},
    "prior-recover": {"model": "gpt", "prior": "recover"},
    "muon-prior-anneal": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.02,
        "prior": "anneal",
    },
    "adam-5e4": {"model": "gpt", "learning_rate": 5e-4},
    "adam-1e3": {"model": "gpt", "learning_rate": 1e-3},
    "adam-2e3": {"model": "gpt", "learning_rate": 2e-3},
    "muon-lr005-adam1e3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.005,
        "adam_lr": 1e-3,
    },
    "muon-lr01-adam1e3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
    },
    "muon-nest-lr01-adam1e3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-lr01-adam1e3-ns3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "ns_steps": 3,
    },
    "prior-fixed-adam1e3": {
        "model": "gpt",
        "prior": "fixed",
        "prior_alpha": 1.0,
        "learning_rate": 1e-3,
    },
    "prior-half-adam1e3": {
        "model": "gpt",
        "prior": "fixed",
        "prior_alpha": 0.5,
        "learning_rate": 1e-3,
    },
    "prior-anneal-adam1e3": {
        "model": "gpt",
        "prior": "anneal",
        "learning_rate": 1e-3,
    },
    "value-res-adam1e3": {
        "model": "value-residual",
        "mode": "residual",
        "learning_rate": 1e-3,
    },
    "muon-prior-fixed-adam1e3": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "prior": "fixed",
        "prior_alpha": 1.0,
    },
    "prior-distill-b05-adam1e3": {
        "model": "gpt",
        "distill": 0.5,
        "learning_rate": 1e-3,
    },
    "prior-distill-b1-adam1e3": {
        "model": "gpt",
        "distill": 1.0,
        "learning_rate": 1e-3,
    },
    "muon-prior-distill-b05": {
        "model": "gpt",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "distill": 0.5,
    },
    "local-conv": {
        "model": "local",
        "local_mode": "conv",
        "conv_kernel": 3,
        "learning_rate": 1e-3,
    },
    "local-conv5": {
        "model": "local",
        "local_mode": "conv",
        "conv_kernel": 5,
        "learning_rate": 1e-3,
    },
    "local-bigram": {
        "model": "local",
        "local_mode": "bigram",
        "learning_rate": 1e-3,
    },
    "local-both": {
        "model": "local",
        "local_mode": "both",
        "conv_kernel": 3,
        "learning_rate": 1e-3,
    },
    "local-bigram-3e4": {
        "model": "local",
        "local_mode": "bigram",
    },
    "local-bigram-2e3": {
        "model": "local",
        "local_mode": "bigram",
        "learning_rate": 2e-3,
    },
    "muon-lr01-local-bigram": {
        "model": "local",
        "local_mode": "bigram",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
    },
    "muon-nest-lr01-local-bigram": {
        "model": "local",
        "local_mode": "bigram",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nest-lr01-local-bigram-ns3": {
        "model": "local",
        "local_mode": "bigram",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "ns_steps": 3,
    },
    "muon-nest-lr01-local-both": {
        "model": "local",
        "local_mode": "both",
        "conv_kernel": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "local-bigram-prior-fixed": {
        "model": "local",
        "local_mode": "bigram",
        "prior": "fixed",
        "prior_alpha": 1.0,
        "learning_rate": 1e-3,
    },
    "local-bias-only": {
        "model": "local",
        "local_mode": "none",
        "bigram_bias": True,
        "learning_rate": 1e-3,
    },
    "local-bigram-bias": {
        "model": "local",
        "local_mode": "bigram",
        "bigram_bias": True,
        "learning_rate": 1e-3,
    },
    "muon-nest-lr01-local-bigram-bias": {
        "model": "local",
        "local_mode": "bigram",
        "bigram_bias": True,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "local-hist2": {
        "model": "local",
        "local_mode": "bigram",
        "history": 2,
        "learning_rate": 1e-3,
    },
    "local-hist3": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "learning_rate": 1e-3,
    },
    "muon-nest-lr01-local-hist2": {
        "model": "local",
        "local_mode": "bigram",
        "history": 2,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nest-lr01-local-hist3": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "local-hist4": {
        "model": "local",
        "local_mode": "bigram",
        "history": 4,
        "learning_rate": 1e-3,
    },
    "local-hist5": {
        "model": "local",
        "local_mode": "bigram",
        "history": 5,
        "learning_rate": 1e-3,
    },
    "muon-nest-lr01-local-hist4": {
        "model": "local",
        "local_mode": "bigram",
        "history": 4,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nest-lr01-local-hist5": {
        "model": "local",
        "local_mode": "bigram",
        "history": 5,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nest-lr01-local-hist3-distill-b05": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 0.5,
    },
    "muon-nest-lr01-local-hist3-distill-b1": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 1.0,
    },
    "muon-nest-lr01-local-hist3-prior-fixed": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "prior": "fixed",
        "prior_alpha": 1.0,
    },
    "gpt-wide66-adam1e3": {
        "model": "gpt",
        "n_embd": 66,
        "n_head": 2,
        "learning_rate": 1e-3,
    },
    "muon-nest-gpt-wide66": {
        "model": "gpt",
        "n_embd": 66,
        "n_head": 2,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "gpt-wide68-adam1e3": {
        "model": "gpt",
        "n_embd": 68,
        "n_head": 4,
        "learning_rate": 1e-3,
    },
    "fsm-la-adam1e3": {
        "model": "fsm-la",
        "learning_rate": 1e-3,
    },
    "lru-adam1e3": {
        "model": "lru",
        "learning_rate": 1e-3,
    },
    "gla-adam1e3": {
        "model": "gla",
        "learning_rate": 1e-3,
    },
    "nca-adam1e3": {
        "model": "nca",
        "nca_steps": 4,
        "learning_rate": 1e-3,
    },
    "nca8-adam1e3": {
        "model": "nca",
        "nca_steps": 8,
        "learning_rate": 1e-3,
    },
    "nca-k5-adam1e3": {
        "model": "nca",
        "nca_steps": 4,
        "nca_kernel": 5,
        "learning_rate": 1e-3,
    },
    "fractal-adam1e3": {
        "model": "fractal",
        "n_layer": 1,
        "learning_rate": 1e-3,
    },
    "local-noattn": {
        "model": "local",
        "local_mode": "both",
        "conv_kernel": 5,
        "history": 3,
        "use_attention": False,
        "learning_rate": 1e-3,
    },
    "local-noattn-mlp": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "use_attention": False,
        "learning_rate": 1e-3,
    },
    "local-lru-hist3": {
        "model": "local-ssm",
        "kind": "lru",
        "history": 3,
        "learning_rate": 1e-3,
    },
    "local-gla-hist3": {
        "model": "local-ssm",
        "kind": "gla",
        "history": 3,
        "learning_rate": 1e-3,
    },
    "muon-fsm-la": {
        "model": "fsm-la",
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-local-noattn": {
        "model": "local",
        "local_mode": "both",
        "conv_kernel": 5,
        "history": 3,
        "use_attention": False,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-local-lru-hist3": {
        "model": "local-ssm",
        "kind": "lru",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-local-gla-hist3": {
        "model": "local-ssm",
        "kind": "gla",
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-local-noattn-mlp": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "use_attention": False,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nca": {
        "model": "nca",
        "nca_steps": 4,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "muon-nca8": {
        "model": "nca",
        "nca_steps": 8,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "distill-local-noattn-mlp": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "use_attention": False,
        "distill": 1.0,
        "learning_rate": 1e-3,
    },
    "distill-nca": {
        "model": "nca",
        "nca_steps": 4,
        "distill": 1.0,
        "learning_rate": 1e-3,
    },
    "muon-distill-local-noattn-mlp": {
        "model": "local",
        "local_mode": "bigram",
        "history": 3,
        "use_attention": False,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 1.0,
    },
    "muon-distill-nca": {
        "model": "nca",
        "nca_steps": 4,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 1.0,
    },
    "nca-hist3-adam1e3": {
        "model": "nca",
        "nca_steps": 4,
        "history": 3,
        "learning_rate": 1e-3,
    },
    "muon-nca-hist3": {
        "model": "nca",
        "nca_steps": 4,
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
    },
    "distill-nca-hist3": {
        "model": "nca",
        "nca_steps": 4,
        "history": 3,
        "distill": 1.0,
        "learning_rate": 1e-3,
    },
    "muon-distill-nca-hist3": {
        "model": "nca",
        "nca_steps": 4,
        "history": 3,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 1.0,
    },
    "local-noattn-mlp-hist5": {
        "model": "local",
        "local_mode": "bigram",
        "history": 5,
        "use_attention": False,
        "learning_rate": 1e-3,
    },
    "local-noattn-mlp-hist7": {
        "model": "local",
        "local_mode": "bigram",
        "history": 7,
        "use_attention": False,
        "learning_rate": 1e-3,
    },
    "muon-distill-noattn-mlp-hist5": {
        "model": "local",
        "local_mode": "bigram",
        "history": 5,
        "use_attention": False,
        "optimizer": "muon",
        "muon_lr": 0.01,
        "adam_lr": 1e-3,
        "nesterov": True,
        "distill": 1.0,
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANTS) + ("all",),
        default=["gpt", "muon-lr02", "value-res", "prior-anneal"],
        help="variant names, or 'all' to run every registered variant",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337])
    parser.add_argument("--stories", type=int, default=DEFAULT_STORIES)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--eval-batches", type=int, default=DEFAULT_EVAL_BATCHES)
    parser.add_argument("--test-stories", type=int, default=DEFAULT_TEST_STORIES)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--prior-order", type=int, default=4)
    parser.add_argument("--prior-discount", type=float, default=0.75)
    parser.add_argument("--prior-smoothing", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser


def build_tokenizer(args: argparse.Namespace) -> tuple[CharTokenizer, list[str], list[str], list[str]]:
    raw = fetch_slice()
    all_stories = extract_stories(raw)
    base = all_stories[: args.stories]
    train_stories, val_stories = split_stories(base, 0.1)
    tokenizer = CharTokenizer.from_text(join_stories(base))
    test_candidates = [
        story
        for story in all_stories[args.stories :]
        if set(story).issubset(tokenizer.stoi)
    ][: args.test_stories]
    return tokenizer, train_stories, val_stories, test_candidates


def make_batches(
    data: torch.Tensor,
    prior_table: torch.Tensor | None,
    batch_size: int,
    block_size: int,
    n_batches: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    generator = torch.Generator().manual_seed(seed)
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for _ in range(n_batches):
        starts = torch.randint(
            0,
            data.numel() - block_size,
            (batch_size,),
            generator=generator,
        ).tolist()
        x = torch.stack([data[start : start + block_size] for start in starts])
        y = torch.stack([data[start + 1 : start + 1 + block_size] for start in starts])
        if prior_table is not None:
            prior = torch.stack(
                [prior_table[start + 1 : start + 1 + block_size] for start in starts]
            )
        else:
            prior = None
        batches.append((x, y, prior))
    return batches


def sample_batch(
    data: torch.Tensor,
    prior_table: torch.Tensor | None,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    starts = torch.randint(
        0,
        data.numel() - block_size,
        (batch_size,),
        generator=generator,
    ).tolist()
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + 1 + block_size] for start in starts])
    if prior_table is not None:
        prior = torch.stack(
            [prior_table[start + 1 : start + 1 + block_size] for start in starts]
        )
    else:
        prior = None
    return x, y, prior


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    alpha: float,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    for x, y, prior in batches:
        x = x.to(device)
        y = y.to(device)
        logits, _ = model(x)
        if prior is not None and alpha != 0.0:
            logits = logits + alpha * prior.to(device)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total += loss.item()
    return total / len(batches)


def build_model(variant: dict[str, Any], vocab_size: int, args: argparse.Namespace) -> torch.nn.Module:
    n_layer = int(variant.get("n_layer", args.n_layer))
    n_head = int(variant.get("n_head", args.n_head))
    n_embd = int(variant.get("n_embd", args.n_embd))
    if variant["model"] == "gpt":
        return GPT(
            Config(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                attn_impl="sdpa",
            )
        )
    if variant["model"] == "value-residual":
        return ValueResidualGPT(
            ValueResidualConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                mode=variant["mode"],
            )
        )
    if variant["model"] == "local":
        return LocalGPT(
            LocalConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                local_mode=variant["local_mode"],
                conv_kernel=variant.get("conv_kernel", 3),
                bigram_bias=variant.get("bigram_bias", False),
                history=variant.get("history", 1),
                use_attention=variant.get("use_attention", True),
            )
        )
    if variant["model"] in ("lru", "gla"):
        return SSM(
            SSMConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_embd=n_embd,
                expand=variant.get("expand", 2),
                chunk_size=variant.get("chunk_size", 16),
                kind=variant["model"],
            )
        )
    if variant["model"] == "local-ssm":
        return LocalSSM(
            LocalSSMConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_embd=n_embd,
                expand=variant.get("expand", 2),
                chunk_size=variant.get("chunk_size", 16),
                kind=variant.get("kind", "lru"),
                history=variant.get("history", 3),
            )
        )
    if variant["model"] == "nca":
        return NCA(
            NCAConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_embd=n_embd,
                n_steps=variant.get("nca_steps", 4),
                kernel_size=variant.get("nca_kernel", 3),
                history=variant.get("history", 0),
            )
        )
    if variant["model"] == "fsm-la":
        return FSM(
            FSMConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                n_scales=variant.get("n_scales", 4),
                decay_min=0.5,
                decay_max=0.99,
                attn_impl="chunkwise",
                chunk_size=variant.get("chunk_size", 64),
            )
        )
    if variant["model"] == "fractal":
        return FractalHierarchy(
            FractalConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                chunk_size=variant.get("chunk_size", 16),
            )
        )
    raise ValueError(f"unknown model: {variant['model']}")


def build_optimizers(
    model: torch.nn.Module,
    variant: dict[str, Any],
    args: argparse.Namespace,
) -> list[torch.optim.Optimizer]:
    learning_rate = float(variant.get("learning_rate", args.learning_rate))
    if variant.get("optimizer") == "muon":
        return build_muon_optimizers(
            model,
            lr=variant.get("muon_lr", 0.02),
            adam_lr=variant.get("adam_lr", learning_rate),
            momentum=0.95,
            weight_decay=0.01,
            nesterov=variant.get("nesterov", False),
            ns_steps=variant.get("ns_steps", 5),
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    decay = [parameter for parameter in trainable if parameter.dim() >= 2]
    no_decay = [parameter for parameter in trainable if parameter.dim() < 2]
    return [
        torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.01},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=learning_rate,
            betas=(0.9, 0.95),
        )
    ]


def prior_alpha(schedule: str, alpha: float, step: int, steps: int) -> float:
    if schedule == "fixed":
        return alpha
    progress = step / max(1, steps)
    if schedule == "anneal":
        return max(0.0, 1.0 - progress)
    if schedule == "recover":
        return max(0.0, 1.0 - progress * 2.0)
    raise ValueError(f"unknown prior schedule: {schedule}")


def run_one(
    variant_name: str,
    seed: int,
    args: argparse.Namespace,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    test_data: torch.Tensor,
    vocab_size: int,
    prior_tables: dict[str, torch.Tensor] | None,
    device: torch.device,
) -> dict[str, Any]:
    variant = VARIANTS[variant_name]
    configure_runtime(seed, args.threads, device)
    model = build_model(variant, vocab_size, args).to(device)
    optimizers = build_optimizers(model, variant, args)

    prior_mode = variant.get("prior")
    distill_beta = float(variant.get("distill", 0.0))
    prior_alpha_fixed = float(variant.get("prior_alpha", 1.0))
    uses_prior = prior_mode is not None or distill_beta > 0.0
    train_prior = None
    val_prior = None
    test_prior = None
    if uses_prior:
        if prior_tables is None:
            raise RuntimeError("prior tables were not built")
        train_prior = prior_tables["train"]
        val_prior = prior_tables["val"]
        test_prior = prior_tables["test"]

    val_eval = make_batches(
        val_data,
        val_prior,
        args.batch,
        args.block_size,
        args.eval_batches,
        seed + 2,
    )
    test_eval = make_batches(
        test_data,
        test_prior,
        args.batch,
        args.block_size,
        args.eval_batches,
        seed + 3,
    )

    generator = torch.Generator().manual_seed(seed)
    ema_decay = float(variant.get("ema", 0.0))
    ema_state: dict[str, torch.Tensor] | None = None
    if ema_decay > 0.0:
        ema_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if value.is_floating_point()
        }

    history: list[dict[str, Any]] = []
    train_time = 0.0
    started = time.perf_counter()
    model.train()
    for step in range(args.steps):
        step_started = time.perf_counter()
        x, y, prior = sample_batch(
            train_data,
            train_prior,
            args.batch,
            args.block_size,
            generator,
        )
        if step % args.eval_every == 0 or step == args.steps - 1:
            if prior_mode is not None:
                alpha = prior_alpha(prior_mode, prior_alpha_fixed, step, args.steps)
            else:
                alpha = 0.0
            val_pure = evaluate(model, val_eval, 0.0, device)
            val_hybrid = (
                evaluate(model, val_eval, 1.0, device)
                if uses_prior
                else val_pure
            )
            history.append(
                {
                    "step": step,
                    "train_alpha": alpha,
                    "val_bpc": val_pure / math.log(2),
                    "val_bpc_prior": val_hybrid / math.log(2),
                    "elapsed_s": time.perf_counter() - started,
                }
            )
            model.train()
        x = x.to(device)
        y = y.to(device)
        if prior is not None:
            prior = prior.to(device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        if prior is not None and prior_mode is not None:
            alpha = prior_alpha(prior_mode, prior_alpha_fixed, step, args.steps)
            if alpha != 0.0:
                logits = logits + alpha * prior
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        if distill_beta > 0.0 and prior is not None:
            teacher_probs = prior.reshape(-1, prior.size(-1)).softmax(dim=-1)
            student_log_probs = F.log_softmax(
                logits.reshape(-1, logits.size(-1)), dim=-1
            )
            soft_loss = -(teacher_probs * student_log_probs).sum(dim=-1).mean()
            loss = loss + distill_beta * soft_loss
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        if ema_state is not None:
            with torch.no_grad():
                for key, value in model.state_dict().items():
                    if key in ema_state:
                        ema_state[key].mul_(ema_decay).add_(
                            value, alpha=1.0 - ema_decay
                        )
        train_time += time.perf_counter() - step_started

    model.eval()
    raw_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    test_pure = evaluate(model, test_eval, 0.0, device)
    test_hybrid = (
        evaluate(model, test_eval, 1.0, device)
        if uses_prior
        else test_pure
    )
    final_val_pure = evaluate(model, val_eval, 0.0, device)
    final_val_hybrid = (
        evaluate(model, val_eval, 1.0, device) if uses_prior else final_val_pure
    )
    test_ema = None
    if ema_state is not None:
        merged = {
            key: ema_state.get(key, raw_state[key]) for key in raw_state
        }
        model.load_state_dict(merged)
        test_ema = evaluate(model, test_eval, 0.0, device)
        model.load_state_dict(raw_state)

    return {
        "variant": variant_name,
        "seed": seed,
        "params": model.num_parameters(),
        "learning_rate": variant.get("learning_rate", args.learning_rate),
        "steps": args.steps,
        "batch": args.batch,
        "block_size": args.block_size,
        "train_tokens": train_data.numel(),
        "val_tokens": val_data.numel(),
        "test_tokens": test_data.numel(),
        "train_time_s": train_time,
        "total_time_s": time.perf_counter() - started,
        "train_tokens_per_s": (
            args.steps * args.batch * args.block_size / max(train_time, 1e-9)
        ),
        "val_bpc": final_val_pure / math.log(2),
        "val_bpc_prior": final_val_hybrid / math.log(2),
        "test_bpc": test_pure / math.log(2),
        "test_bpc_prior": test_hybrid / math.log(2),
        "test_bpc_ema": test_ema / math.log(2) if test_ema is not None else None,
        "history": history,
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({run["variant"] for run in runs})
    summary: dict[str, Any] = {}
    for variant in variants:
        subset = [run for run in runs if run["variant"] == variant]
        entry: dict[str, Any] = {"seeds": [run["seed"] for run in subset]}
        for key in (
            "params",
            "train_time_s",
            "train_tokens_per_s",
            "val_bpc",
            "val_bpc_prior",
            "test_bpc",
            "test_bpc_prior",
            "test_bpc_ema",
        ):
            values = [float(run[key]) for run in subset if run.get(key) is not None]
            if not values:
                continue
            entry[key] = {
                "mean": statistics.mean(values),
                "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
        summary[variant] = entry
    return summary


def write_markdown(
    path: Path,
    runs: list[dict[str, Any]],
    summary: dict[str, Any],
    timestamp: datetime,
    settings: dict[str, Any],
    ngram_metrics: dict[str, Any] | None,
) -> None:
    lines = [
        "# Cheaper-and-smarter screening",
        "",
        f"Generated: {timestamp.isoformat(timespec='seconds')}",
        "",
        (
            f"Settings: {settings['stories']} stories, {settings['steps']} steps, "
            f"batch {settings['batch']}, block {settings['block_size']}, "
            f"eval batches {settings['eval_batches']}, device {settings['device']}."
        ),
        "",
    ]
    if ngram_metrics:
        lines.extend(
            [
                (
                    f"N-gram prior: order {ngram_metrics['order']}, "
                    f"test BPC {ngram_metrics['test_bpc']:.4f}, "
                    f"val BPC {ngram_metrics['val_bpc']:.4f}, "
                    f"unique contexts {ngram_metrics['unique_contexts']:,}, "
                    f"count entries {ngram_metrics['count_entries']:,}."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "| variant | params | test BPC | test BPC + prior | test BPC EMA | train tok/s | train s |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def cell(entry: dict[str, Any] | None, digits: int = 4) -> str:
        if not entry:
            return "-"
        if entry["n"] > 1:
            return f"{entry['mean']:.{digits}f} ± {entry['std']:.{digits}f}"
        return f"{entry['mean']:.{digits}f}"

    for variant, entry in summary.items():
        params = entry.get("params", {}).get("mean", 0.0)
        lines.append(
            f"| `{variant}` | {params:,.0f} | "
            f"{cell(entry.get('test_bpc'))} | "
            f"{cell(entry.get('test_bpc_prior'))} | "
            f"{cell(entry.get('test_bpc_ema'))} | "
            f"{cell(entry.get('train_tokens_per_s'), 0)} | "
            f"{cell(entry.get('train_time_s'), 2)} |"
        )
    lines.extend(
        [
            "",
            "For prior variants, `test BPC` is the pure transformer (prior alpha 0)",
            "and `test BPC + prior` is the hybrid (prior alpha 1).",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if "all" in args.variants:
        if len(args.variants) != 1:
            raise SystemExit("'all' cannot be combined with other variants")
        args.variants = list(VARIANTS)
    if args.stories < 2:
        raise SystemExit("--stories must be at least 2")
    if args.steps < 1 or args.batch < 1 or args.block_size < 2:
        raise SystemExit("invalid steps/batch/block")
    if args.eval_every < 1 or args.eval_batches < 1:
        raise SystemExit("invalid eval settings")
    if args.test_stories < 1:
        raise SystemExit("--test-stories must be positive")

    device = resolve_device(args.device)
    tokenizer, train_stories, val_stories, test_stories = build_tokenizer(args)
    train_tokens = tokenizer.encode(join_stories(train_stories)).tolist()
    val_tokens = tokenizer.encode(join_stories(val_stories)).tolist()
    test_tokens = tokenizer.encode(join_stories(test_stories)).tolist()
    train_data = torch.tensor(train_tokens, dtype=torch.long)
    val_data = torch.tensor(val_tokens, dtype=torch.long)
    test_data = torch.tensor(test_tokens, dtype=torch.long)
    vocab_size = tokenizer.vocab_size
    if vocab_size != int(train_data.max().item()) + 1:
        raise RuntimeError("vocab size does not match tokenized data")

    needs_prior = any(
        VARIANTS[name].get("prior") or VARIANTS[name].get("distill")
        for name in args.variants
    )
    prior_tables: dict[str, torch.Tensor] | None = None
    ngram_metrics: dict[str, Any] | None = None
    if needs_prior:
        prior_start = time.perf_counter()
        prior = NgramPrior(
            order=args.prior_order,
            discount=args.prior_discount,
            alpha=args.prior_smoothing,
            vocab_size=vocab_size,
        )
        prior.fit(train_tokens)
        prior_tables = {
            "train": prior.log_prob_table(train_tokens),
            "val": prior.log_prob_table(val_tokens),
            "test": prior.log_prob_table(test_tokens),
        }
        prior_summary = prior.summary()

        def exact_bpc(tokens: list[int], table: torch.Tensor) -> float:
            target = torch.tensor(tokens, dtype=torch.long)
            positions = torch.arange(1, len(tokens))
            log_probs = table[positions, target[1:]]
            return float(-log_probs.mean().item() / math.log(2))

        ngram_metrics = {
            **prior_summary,
            "val_bpc": exact_bpc(val_tokens, prior_tables["val"]),
            "test_bpc": exact_bpc(test_tokens, prior_tables["test"]),
            "table_mb": prior_tables["train"].numel() * 4 / (1024 * 1024),
            "fit_and_table_s": time.perf_counter() - prior_start,
        }
        print(
            f"prior: order {prior.order} | val BPC {ngram_metrics['val_bpc']:.4f} | "
            f"test BPC {ngram_metrics['test_bpc']:.4f} | "
            f"build {ngram_metrics['fit_and_table_s']:.1f}s | "
            f"train table {ngram_metrics['table_mb']:.1f} MiB",
            flush=True,
        )

    runs: list[dict[str, Any]] = []
    for variant in args.variants:
        for seed in args.seeds:
            print(f"=== {variant} seed {seed} ===", flush=True)
            result = run_one(
                variant,
                seed,
                args,
                train_data,
                val_data,
                test_data,
                vocab_size,
                prior_tables,
                device,
            )
            runs.append(result)
            print(
                f"  test {result['test_bpc']:.4f} pure | "
                f"{result['test_bpc_prior']:.4f} prior | "
                f"{result['test_bpc_ema'] if result['test_bpc_ema'] is None else round(result['test_bpc_ema'], 4)} ema | "
                f"train {result['train_tokens_per_s']:,.0f} tok/s | "
                f"{result['train_time_s']:.2f}s",
                flush=True,
            )

    timestamp = datetime.now().astimezone()
    summary = summarize(runs)
    report = {
        "schema_version": 1,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "settings": {
            "stories": args.stories,
            "steps": args.steps,
            "eval_every": args.eval_every,
            "batch": args.batch,
            "block_size": args.block_size,
            "eval_batches": args.eval_batches,
            "test_stories": args.test_stories,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "learning_rate": args.learning_rate,
            "threads": args.threads,
            "device": str(device),
        },
        "ngram": ngram_metrics,
        "runs": runs,
        "summary": summary,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / f"research_{timestamp:%Y%m%d-%H%M%S}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_markdown(md_path, runs, summary, timestamp, report["settings"], ngram_metrics)
    print(f"\nreport: {json_path}", flush=True)
    print(f"table:  {md_path}", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
