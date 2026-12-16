"""Measure throughput for the training model on CPU.

Train mode times forward+backward on random batches. Inference mode times
forward-only batches. Generate mode times sequential decoding from a prompt
and prints the generated text. With --checkpoint, the config, weights, and
tokenizer are loaded from a trained checkpoint.

Every run writes a timestamped JSON report under reports/.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from src.pipeline import ROOT, build_model
from src.runtime import (
    configure_runtime,
    device_label,
    resolve_arch_device,
    resolve_device,
    synchronize,
)
from src.tokenizer import Tokenizer, load_tokenizer

REPORT_SCHEMA_VERSION = 2


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="load config, weights, and tokenizer from a checkpoint",
    )
    parser.add_argument(
        "--mode",
        choices=("train", "inference", "generate"),
        default="train",
    )
    parser.add_argument(
        "--arch",
        choices=(
            "gpt",
            "fsm-la",
            "fsm-r",
            "gpt-hybrid",
            "lru",
            "gla",
            "recursive",
            "fractal",
            "vsa",
            "nca",
            "mdlm",
            "byte-patch",
            "mor",
            "lowrank",
            "mod",
            "local",
            "local-ssm",
            "value-residual",
        ),
        default="gpt",
        help="architecture used when no checkpoint is given",
    )
    parser.add_argument(
        "--gpt-attn", choices=("manual", "sdpa"), default="sdpa"
    )
    parser.add_argument(
        "--fsm-attn", choices=("quadratic", "chunkwise"), default="chunkwise"
    )
    parser.add_argument("--fsm-chunk-size", type=int, default=64)
    parser.add_argument("--hybrid-pattern", default="1:1")
    parser.add_argument("--reservoir-feature-chunk-size", type=int, default=128)
    parser.add_argument(
        "--batch", type=int, default=16, help="batch size for train/inference"
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--fsm-scales", type=int, default=4)
    parser.add_argument("--fsm-decay-min", type=float, default=0.5)
    parser.add_argument("--fsm-decay-max", type=float, default=0.99)
    parser.add_argument("--fsm-no-pos-emb", action="store_true")
    parser.add_argument("--fsm-feature-dim", type=int, default=8)
    parser.add_argument("--reservoir-seed", type=int, default=1337)
    parser.add_argument("--ssm-expand", type=int, default=2)
    parser.add_argument("--ssm-chunk-size", type=int, default=16)
    parser.add_argument("--recursive-blocks", type=int, default=2)
    parser.add_argument("--recursive-steps", type=int, default=4)
    parser.add_argument("--fractal-blocks", type=int, default=1)
    parser.add_argument("--fractal-chunk-size", type=int, default=16)
    parser.add_argument("--vsa-scales", type=int, default=4)
    parser.add_argument("--vsa-feature-dim", type=int, default=16)
    parser.add_argument("--vsa-readout-hidden", type=int, default=64)
    parser.add_argument("--vsa-chunk-size", type=int, default=16)
    parser.add_argument("--vsa-decay-min", type=float, default=0.5)
    parser.add_argument("--vsa-decay-max", type=float, default=0.99)
    parser.add_argument("--nca-steps", type=int, default=4)
    parser.add_argument("--nca-kernel", type=int, default=3)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--mor-recursions", type=int, default=2)
    parser.add_argument("--lowrank-rank", type=int, default=16)
    parser.add_argument("--mod-capacity", type=float, default=0.5)
    parser.add_argument("--mod-all-layers", action="store_true")
    parser.add_argument(
        "--local-mode",
        choices=("none", "conv", "bigram", "both"),
        default="bigram",
    )
    parser.add_argument("--local-history", type=int, default=1)
    parser.add_argument("--local-conv-kernel", type=int, default=3)
    parser.add_argument("--local-bigram-bias", action="store_true")
    parser.add_argument("--local-no-attention", action="store_true")
    parser.add_argument(
        "--local-ssm-kind", choices=("lru", "gla"), default="lru"
    )
    parser.add_argument("--nca-history", type=int, default=0)
    parser.add_argument(
        "--value-residual-mode",
        choices=("residual", "shared"),
        default="residual",
    )
    parser.add_argument("--diffusion-mask-min", type=float, default=0.05)
    parser.add_argument("--diffusion-mask-max", type=float, default=1.0)
    parser.add_argument("--diffusion-sampling-steps", type=int, default=32)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=79,
        help="default matches the 2000-story training slice",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--gen-tokens",
        type=int,
        default=100,
        help="tokens to decode in generate mode",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="compute device; auto prefers CUDA, then MPS, then CPU",
    )
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.mode == "generate" and args.checkpoint is None:
        raise SystemExit("--mode generate requires --checkpoint")
    if args.checkpoint is not None and not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    if args.batch < 1 or args.iters < 1:
        raise SystemExit("--batch and --iters must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")
    if args.gen_tokens < 1:
        raise SystemExit("--gen-tokens must be positive")
    if args.threads < 0:
        raise SystemExit("--threads must be non-negative (0 means auto)")

    payload: dict[str, Any] | None = None
    tokenizer: Tokenizer | None = None
    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        arch = payload.get("arch", "gpt")
        model = build_model(arch, payload["config"])
        model.load_state_dict(payload["model_state"])
        tokenizer = load_tokenizer(payload)
    else:
        arch = args.arch
        if arch == "gpt":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "attn_impl": args.gpt_attn,
            }
        elif arch == "fsm-la":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "n_scales": args.fsm_scales,
                "decay_min": args.fsm_decay_min,
                "decay_max": args.fsm_decay_max,
                "use_pos_emb": not args.fsm_no_pos_emb,
                "attn_impl": args.fsm_attn,
                "chunk_size": args.fsm_chunk_size,
            }
        elif arch == "gpt-hybrid":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "n_scales": args.fsm_scales,
                "decay_min": args.fsm_decay_min,
                "decay_max": args.fsm_decay_max,
                "use_pos_emb": not args.fsm_no_pos_emb,
                "pattern": args.hybrid_pattern,
                "attn_impl": args.fsm_attn,
                "chunk_size": args.fsm_chunk_size,
            }
        elif arch == "fsm-r":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_scales": args.fsm_scales,
                "feature_dim": args.fsm_feature_dim,
                "decay_min": args.fsm_decay_min,
                "decay_max": args.fsm_decay_max,
                "reservoir_seed": args.reservoir_seed,
                "feature_impl": "scan",
                "feature_chunk_size": args.reservoir_feature_chunk_size,
            }
        elif arch in ("lru", "gla"):
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_embd": args.n_embd,
                "expand": args.ssm_expand,
                "chunk_size": args.ssm_chunk_size,
                "kind": arch,
            }
        elif arch == "recursive":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.recursive_blocks,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "n_recursions": args.recursive_steps,
            }
        elif arch == "fractal":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.fractal_blocks,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "chunk_size": args.fractal_chunk_size,
            }
        elif arch == "vsa":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_scales": args.vsa_scales,
                "feature_dim": args.vsa_feature_dim,
                "decay_min": args.vsa_decay_min,
                "decay_max": args.vsa_decay_max,
                "readout_hidden": args.vsa_readout_hidden,
                "chunk_size": args.vsa_chunk_size,
            }
        elif arch == "nca":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_embd": args.n_embd,
                "n_steps": args.nca_steps,
                "kernel_size": args.nca_kernel,
                "history": args.nca_history,
            }
        elif arch == "byte-patch":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "patch_size": args.patch_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
            }
        elif arch == "mor":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "n_recursions": args.mor_recursions,
            }
        elif arch == "lowrank":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "rank": args.lowrank_rank,
            }
        elif arch == "mod":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "capacity": args.mod_capacity,
                "first_layer_dense": not args.mod_all_layers,
            }
        elif arch == "local":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "local_mode": args.local_mode,
                "conv_kernel": args.local_conv_kernel,
                "bigram_bias": args.local_bigram_bias,
                "history": args.local_history,
                "use_attention": not args.local_no_attention,
            }
        elif arch == "local-ssm":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_embd": args.n_embd,
                "expand": args.ssm_expand,
                "chunk_size": args.ssm_chunk_size,
                "kind": args.local_ssm_kind,
                "history": args.local_history,
            }
        elif arch == "value-residual":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "mode": args.value_residual_mode,
            }
        elif arch == "mdlm":
            config_dict = {
                "vocab_size": args.vocab_size,
                "block_size": args.block_size,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "n_embd": args.n_embd,
                "mask_ratio_min": args.diffusion_mask_min,
                "mask_ratio_max": args.diffusion_mask_max,
                "sampling_steps": args.diffusion_sampling_steps,
            }
        else:
            raise SystemExit(f"unknown architecture: {arch}")
        model = build_model(arch, config_dict)

    device = resolve_arch_device(resolve_device(args.device), arch)
    configure_runtime(args.seed, args.threads, device)
    model = model.to(device)
    config = model.cfg
    parameter_count = model.num_parameters()
    tokens_per_second: float
    milliseconds_per_step: float | None = None
    milliseconds_per_token: float | None = None
    sample: str | None = None

    if args.mode == "train":
        model.train()
        tokens_per_step = args.batch * config.block_size
        batches = [
            (
                torch.randint(
                    0,
                    config.vocab_size,
                    (args.batch, config.block_size),
                    device=device,
                ),
                torch.randint(
                    0,
                    config.vocab_size,
                    (args.batch, config.block_size),
                    device=device,
                ),
            )
            for _ in range(args.iters)
        ]

        for _ in range(args.warmup):
            model.zero_grad(set_to_none=True)
            _, loss = model(*batches[0])
            if loss is None:
                raise RuntimeError("model returned no loss")
            loss.backward()
        model.zero_grad(set_to_none=True)

        synchronize(device)
        start = time.perf_counter()
        for x, y in batches:
            model.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("model returned no loss")
            loss.backward()
        synchronize(device)
        elapsed = time.perf_counter() - start
        model.zero_grad(set_to_none=True)

        tokens_per_second = tokens_per_step * args.iters / elapsed
        milliseconds_per_step = 1000.0 * elapsed / args.iters

    elif args.mode == "inference":
        model.eval()
        tokens_per_step = args.batch * config.block_size
        batches = [
            (
                torch.randint(
                    0,
                    config.vocab_size,
                    (args.batch, config.block_size),
                    device=device,
                ),
                torch.randint(
                    0,
                    config.vocab_size,
                    (args.batch, config.block_size),
                    device=device,
                ),
            )
            for _ in range(args.iters)
        ]

        with torch.no_grad():
            for _ in range(args.warmup):
                model(batches[0][0])
            synchronize(device)
            start = time.perf_counter()
            for x, _ in batches:
                model(x)
            synchronize(device)
            elapsed = time.perf_counter() - start

        tokens_per_second = tokens_per_step * args.iters / elapsed
        milliseconds_per_step = 1000.0 * elapsed / args.iters

    else:
        if tokenizer is None:
            raise RuntimeError("generate mode requires a tokenizer")
        model.eval()
        prompt_ids = tokenizer.encode(args.prompt).unsqueeze(0).to(device)

        for _ in range(3):
            model.generate(prompt_ids, 8, args.temperature)
        synchronize(device)
        start = time.perf_counter()
        output = model.generate(prompt_ids, args.gen_tokens, args.temperature)
        synchronize(device)
        elapsed = time.perf_counter() - start

        tokens_per_second = args.gen_tokens / elapsed
        milliseconds_per_token = 1000.0 * elapsed / args.gen_tokens
        sample = tokenizer.decode(output[0].tolist())

    timestamp = datetime.now().astimezone()
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "mode": args.mode,
        "git_commit": git_commit(),
        "command": " ".join(getattr(sys, "orig_argv", sys.argv)),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
        "device_name": device_label(device),
        "cuda_available": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "config": asdict(config),
        "arch": arch,
        "params": parameter_count,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_step": payload.get("step") if payload else None,
        "elapsed_s": elapsed,
        "tok_per_s": tokens_per_second,
    }
    if args.mode == "generate":
        report.update(
            {
                "prompt": args.prompt,
                "temperature": args.temperature,
                "gen_tokens": args.gen_tokens,
                "warmup_tokens": 8,
                "warmup_repeats": 3,
                "ms_per_token": milliseconds_per_token,
                "sample": sample,
            }
        )
    else:
        report.update(
            {
                "batch_size": args.batch,
                "block_size": config.block_size,
                "tokens_per_step": args.batch * config.block_size,
                "warmup": args.warmup,
                "iters": args.iters,
                "ms_per_step": milliseconds_per_step,
            }
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"bench_{timestamp:%Y%m%d-%H%M%S}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print(f"mode: {args.mode}", flush=True)
    if args.checkpoint is not None:
        step = payload.get("step") if payload else "?"
        print(f"checkpoint: {args.checkpoint} | step {step}", flush=True)
    print(
        f"device: {device_label(device)} | "
        f"cuda_available: {torch.cuda.is_available()} | "
        f"torch: {torch.__version__} | threads: {torch.get_num_threads()}",
        flush=True,
    )
    description = model.describe() if hasattr(model, "describe") else ""
    print(
        f"model: {parameter_count / 1e6:.3f}M params | arch {arch} | "
        f"{description} | ctx {config.block_size} | vocab {config.vocab_size}",
        flush=True,
    )
    if args.mode == "generate":
        print(
            f"prompt: {args.prompt!r} | generated: {args.gen_tokens} tokens | "
            f"temperature: {args.temperature}",
            flush=True,
        )
        print(
            f"throughput: {tokens_per_second:,.1f} tok/s",
            flush=True,
        )
        print(
            f"latency: {milliseconds_per_token:.3f} ms/token",
            flush=True,
        )
        print("sample:", flush=True)
        print(sample, flush=True)
    else:
        print(
            f"batch: {args.batch} x {config.block_size} = "
            f"{args.batch * config.block_size:,} tokens/step",
            flush=True,
        )
        print(f"warmup: {args.warmup} | iters: {args.iters}", flush=True)
        print(
            f"throughput: {tokens_per_second:,.1f} tok/s",
            flush=True,
        )
        print(
            f"latency: {milliseconds_per_step:.3f} ms/step",
            flush=True,
        )
    print(f"elapsed: {elapsed:.3f} s", flush=True)
    print(f"report: {report_path}", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
