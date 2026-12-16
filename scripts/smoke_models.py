"""Smoke-test every architecture without training it.

Builds a tiny model per architecture, runs one forward/backward pass, decodes a
few tokens, and round-trips a checkpoint.  This is an implementation check, not
a training experiment.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import torch

from src.pipeline import CharTokenizer, build_model, save_checkpoint

BASE = {"vocab_size": 20, "block_size": 32}


def configs() -> dict[str, dict[str, Any]]:
    return {
        "gpt": {
            **BASE,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "attn_impl": "sdpa",
        },
        "fsm-la": {
            **BASE,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "n_scales": 3,
            "decay_min": 0.5,
            "decay_max": 0.99,
            "attn_impl": "chunkwise",
            "chunk_size": 8,
        },
        "fsm-r": {
            **BASE,
            "n_scales": 3,
            "feature_dim": 4,
            "decay_min": 0.5,
            "decay_max": 0.99,
            "reservoir_seed": 1,
            "feature_impl": "scan",
            "feature_chunk_size": 8,
        },
        "gpt-hybrid": {
            **BASE,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "n_scales": 3,
            "decay_min": 0.5,
            "decay_max": 0.99,
            "use_pos_emb": True,
            "pattern": "1:1",
            "attn_impl": "chunkwise",
            "chunk_size": 8,
        },
        "lru": {
            **BASE,
            "n_layer": 2,
            "n_embd": 16,
            "expand": 2,
            "chunk_size": 8,
            "kind": "lru",
        },
        "gla": {
            **BASE,
            "n_layer": 2,
            "n_embd": 16,
            "expand": 2,
            "chunk_size": 8,
            "kind": "gla",
        },
        "recursive": {
            **BASE,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "n_recursions": 3,
        },
        "fractal": {
            **BASE,
            "n_layer": 1,
            "n_head": 4,
            "n_embd": 16,
            "chunk_size": 8,
        },
        "vsa": {
            **BASE,
            "n_scales": 3,
            "feature_dim": 4,
            "readout_hidden": 16,
            "chunk_size": 8,
        },
        "nca": {
            **BASE,
            "n_embd": 16,
            "n_steps": 3,
            "kernel_size": 3,
            "history": 2,
        },
        "mdlm": {
            **BASE,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "sampling_steps": 4,
        },
        "byte-patch": {
            "vocab_size": 256,
            "block_size": 32,
            "patch_size": 4,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
        },
        "mor": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 1,
            "n_head": 4,
            "n_embd": 16,
            "n_recursions": 2,
        },
        "lowrank": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "rank": 4,
        },
        "mod": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 3,
            "n_head": 4,
            "n_embd": 16,
            "capacity": 0.5,
            "first_layer_dense": True,
        },
        "local": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "local_mode": "both",
            "conv_kernel": 3,
            "bigram_bias": True,
            "history": 2,
        },
        "local-ssm": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_embd": 16,
            "expand": 2,
            "chunk_size": 8,
            "kind": "lru",
            "history": 2,
        },
        "value-residual": {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "mode": "residual",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arch",
        action="append",
        choices=tuple(configs()),
        help="architecture to check; repeatable; defaults to all",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--device", choices=("cpu", "cuda", "mps"), default="cpu"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = CharTokenizer(
        stoi={chr(97 + index): index for index in range(20)},
        itos={index: chr(97 + index) for index in range(20)},
    )
    selected = args.arch or list(configs())
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        for arch in selected:
            config = configs()[arch]
            try:
                model = build_model(arch, config).to(device)
                inputs = torch.randint(
                    0, config["vocab_size"], (2, 32), device=device
                )
                targets = torch.randint(
                    0, config["vocab_size"], (2, 32), device=device
                )
                model.train()
                logits, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("model returned no loss")
                loss.backward()
                model.eval()
                with torch.no_grad():
                    generated = model.generate(inputs[:1, :5], 3, 0.8)
                path = Path(directory) / f"{arch}.pt"
                save_checkpoint(path, model, tokenizer, 0, [])
                payload = torch.load(path, map_location="cpu", weights_only=True)
                restored = build_model(payload["arch"], payload["config"])
                restored.load_state_dict(payload["model_state"])
                print(
                    f"PASS {arch:12s} logits {tuple(logits.shape)} "
                    f"generated {tuple(generated.shape)} "
                    f"params {model.num_parameters():,} "
                    f"checkpoint {path.stat().st_size / 1024:.1f} KiB",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - smoke test reports all failures
                failures += 1
                print(f"FAIL {arch:12s} {type(exc).__name__}: {exc}", flush=True)
    return 1 if failures else 0


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
