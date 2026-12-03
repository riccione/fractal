"""Measure forward+backward throughput for the training model on CPU.

The benchmark uses random token batches, warms up first, and writes a
timestamped JSON report under reports/ so runs can be compared later.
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

import torch

from src.pipeline import ROOT, Config, GPT, configure_runtime

REPORT_SCHEMA_VERSION = 1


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
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=79,
        help="default matches the 2000-story training slice",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.batch < 1 or args.iters < 1:
        raise SystemExit("--batch and --iters must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")

    configure_runtime(args.seed, args.threads)
    config = Config(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )
    model = GPT(config)
    model.train()

    tokens_per_step = args.batch * args.block_size
    batches = [
        (
            torch.randint(0, config.vocab_size, (args.batch, config.block_size)),
            torch.randint(0, config.vocab_size, (args.batch, config.block_size)),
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

    start = time.perf_counter()
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("model returned no loss")
        loss.backward()
    elapsed = time.perf_counter() - start
    model.zero_grad(set_to_none=True)

    tokens_per_second = tokens_per_step * args.iters / elapsed
    milliseconds_per_step = 1000.0 * elapsed / args.iters
    parameter_count = model.num_parameters()

    timestamp = datetime.now().astimezone()
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "command": " ".join(getattr(sys, "orig_argv", sys.argv)),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "config": asdict(config),
        "params": parameter_count,
        "batch_size": args.batch,
        "block_size": args.block_size,
        "tokens_per_step": tokens_per_step,
        "warmup": args.warmup,
        "iters": args.iters,
        "elapsed_s": elapsed,
        "tok_per_s": tokens_per_second,
        "ms_per_step": milliseconds_per_step,
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"bench_{timestamp:%Y%m%d-%H%M%S}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print(
        f"device: cpu | cuda_available: {torch.cuda.is_available()} | "
        f"torch: {torch.__version__} | threads: {torch.get_num_threads()}"
    )
    print(
        f"model: {parameter_count / 1e6:.3f}M params | {config.n_layer}L/"
        f"{config.n_head}H/{config.n_embd}d | ctx {config.block_size} | "
        f"vocab {config.vocab_size}"
    )
    print(
        f"batch: {args.batch} x {config.block_size} = "
        f"{tokens_per_step:,} tokens/step"
    )
    print(f"warmup: {args.warmup} | iters: {args.iters}")
    print(f"throughput: {tokens_per_second:,.1f} tok/s")
    print(f"latency: {milliseconds_per_step:.3f} ms/step")
    print(f"elapsed: {elapsed:.3f} s")
    print(f"report: {report_path}")


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
