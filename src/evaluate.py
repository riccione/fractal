"""Evaluate a trained checkpoint and generate samples.

Loads the weights, config, and tokenizer from a checkpoint, optionally
recomputes train/val/test loss on the cached TinyStories slice, and writes a
timestamped JSON report under reports/.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from src.pipeline import (
    ROOT,
    build_model,
    estimate_loss,
    extract_stories,
    fetch_slice,
    join_stories,
    make_eval_batches,
    sample_text,
    split_stories,
)
from src.runtime import (
    configure_runtime,
    device_label,
    resolve_arch_device,
    resolve_device,
)
from src.tokenizer import CharTokenizer, Tokenizer, load_tokenizer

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


def load_checkpoint(
    path: Path,
) -> tuple[torch.nn.Module, Tokenizer, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    arch = payload.get("arch", "gpt")
    model = build_model(arch, payload["config"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    tokenizer = load_tokenizer(payload)
    return model, tokenizer, payload


def split_metrics(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    stories: Sequence[str],
    config: Any,
    batch_size: int,
    eval_batches: int,
    seed: int,
) -> dict[str, float | int]:
    text = join_stories(stories)
    data = tokenizer.encode(text)
    characters = max(1, len(text))
    byte_count = max(1, len(text.encode("utf-8")))
    tokens = data.numel()
    tokens_per_char = tokens / characters
    bytes_per_char = byte_count / characters
    batches = make_eval_batches(data, batch_size, config.block_size, eval_batches, seed)
    loss = estimate_loss(model, batches)
    bits_per_token = loss / math.log(2)
    bits_per_char = bits_per_token * tokens_per_char
    bits_per_byte = bits_per_char / bytes_per_char
    return {
        "stories": len(stories),
        "chars": characters,
        "bytes": byte_count,
        "tokens": tokens,
        "tokens_per_char": tokens_per_char,
        "bytes_per_char": bytes_per_char,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_token": bits_per_token,
        "bits_per_char": bits_per_char,
        "bits_per_byte": bits_per_byte,
        "char_perplexity": 2**bits_per_char,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt"
    )
    parser.add_argument("--stories", type=int, default=2000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--test-stories",
        type=int,
        default=0,
        help="unseen stories after --stories to evaluate as a test split",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads; 0 uses all available CPUs",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="compute device; auto prefers CUDA, then MPS, then CPU",
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="skip data loading and loss evaluation; only generate samples",
    )
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--gen-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.stories < 2:
        raise SystemExit("--stories must be at least 2")
    if args.test_stories < 0:
        raise SystemExit("--test-stories must be non-negative")
    if args.batch < 1 or args.eval_batches < 1:
        raise SystemExit("--batch and --eval-batches must be positive")
    if args.samples < 1 or args.gen_tokens < 1:
        raise SystemExit("--samples and --gen-tokens must be positive")
    if args.threads < 0:
        raise SystemExit("--threads must be non-negative (0 means auto)")
    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be between 0 and 1")
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    started = time.perf_counter()
    model, tokenizer, payload = load_checkpoint(args.checkpoint)
    arch = payload.get("arch", "gpt")
    device = resolve_arch_device(resolve_device(args.device), arch)
    configure_runtime(args.seed, args.threads, device)
    model = model.to(device)
    config = model.cfg
    parameter_count = model.num_parameters()
    description = model.describe() if hasattr(model, "describe") else ""
    print(
        f"checkpoint: {args.checkpoint} | step {payload.get('step')} | "
        f"{parameter_count / 1e6:.3f}M params | arch {arch} | "
        f"{description} | ctx {config.block_size} | "
        f"device {device_label(device)}",
        flush=True,
    )
    if payload.get("data_unit") == "bags" and payload.get("phase") == "bags":
        print(
            "warning: this checkpoint ended in the superposition phase; "
            "token BPC is a diagnostic, not a recovered next-token result",
            flush=True,
        )

    splits: dict[str, dict[str, float | int]] = {}
    logged_final: dict[str, float] | None = None
    reproduction: dict[str, float] | None = None
    test_available = 0
    test_used = 0

    if not args.sample_only:
        raw = fetch_slice()
        all_stories = extract_stories(raw)
        if len(all_stories) < args.stories:
            raise SystemExit(
                f"slice contains {len(all_stories):,} complete stories, "
                f"need {args.stories:,}"
            )
        base_stories = all_stories[: args.stories]
        train_stories, val_stories = split_stories(base_stories, args.val_fraction)

        splits["train"] = split_metrics(
            model,
            tokenizer,
            train_stories,
            config,
            args.batch,
            args.eval_batches,
            args.seed + 1,
        )
        splits["val"] = split_metrics(
            model,
            tokenizer,
            val_stories,
            config,
            args.batch,
            args.eval_batches,
            args.seed + 2,
        )
        if args.test_stories:
            if isinstance(tokenizer, CharTokenizer):
                candidates = [
                    story
                    for story in all_stories[args.stories :]
                    if set(story).issubset(tokenizer.stoi)
                ]
            else:
                candidates = list(all_stories[args.stories :])
            test_stories = candidates[: args.test_stories]
            test_available = len(candidates)
            test_used = len(test_stories)
            if len(test_stories) < args.test_stories:
                print(
                    f"warning: only {len(test_stories):,} test stories "
                    f"available (requested {args.test_stories:,})",
                    flush=True,
                )
            if test_stories:
                splits["test"] = split_metrics(
                    model,
                    tokenizer,
                    test_stories,
                    config,
                    args.batch,
                    args.eval_batches,
                    args.seed + 3,
                )

        history = payload.get("history") or []
        if history:
            logged_final = history[-1]
            reproduction = {
                "train_delta": splits["train"]["loss"]
                - float(logged_final["train_loss"]),
                "val_delta": splits["val"]["loss"] - float(logged_final["val_loss"]),
            }

        for name, metrics in splits.items():
            print(
                f"{name:5s}: loss {metrics['loss']:.4f} | "
                f"ppl {metrics['perplexity']:8.2f} | "
                f"bpc {metrics['bits_per_char']:.4f} | "
                f"bpb {metrics['bits_per_byte']:.4f} | "
                f"tok/char {metrics['tokens_per_char']:.3f} | "
                f"{metrics['chars']:,} chars",
                flush=True,
            )
        if reproduction is not None:
            print(
                f"reproduction delta vs logged final: "
                f"train {reproduction['train_delta']:+.6f} | "
                f"val {reproduction['val_delta']:+.6f}",
                flush=True,
            )

    samples: list[dict[str, float | int | str]] = []
    for index in range(args.samples):
        seed = args.seed + index
        torch.manual_seed(seed)
        text = sample_text(
            model, tokenizer, args.prompt, args.gen_tokens, args.temperature
        )
        samples.append(
            {
                "seed": seed,
                "temperature": args.temperature,
                "text": text,
            }
        )
        print(
            f"\nsample {index} (temperature={args.temperature}, seed={seed}):",
            flush=True,
        )
        print(text, flush=True)

    timestamp = datetime.now().astimezone()
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "command": " ".join(getattr(sys, "orig_argv", sys.argv)),
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_step": payload.get("step"),
        "checkpoint_torch_version": payload.get("torch_version"),
        "arch": arch,
        "config": asdict(config),
        "params": parameter_count,
        "tokenizer": {
            "kind": tokenizer.kind,
            "vocab_size": tokenizer.vocab_size,
        },
        "torch": str(torch.__version__),
        "device": str(device),
        "device_name": device_label(device),
        "cuda_available": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "data": {
            "stories": args.stories,
            "val_fraction": args.val_fraction,
            "test_stories_requested": args.test_stories,
            "test_stories_available": test_available,
            "test_stories_used": test_used,
            "batch_size": args.batch,
            "eval_batches": args.eval_batches,
            "seed": args.seed,
        },
        "splits": splits or None,
        "history": payload.get("history"),
        "training": {
            key: payload.get(key)
            for key in (
                "target_bpc",
                "target_reached",
                "target_step",
                "target_time_s",
                "tokens_seen",
                "tokens_per_char",
                "tokenizer",
                "data_unit",
                "bag_size",
                "bag_ratio",
                "bag_weight",
                "tst_steps",
                "phase",
                "text_tokens_seen",
            )
            if key in payload
        },
        "logged_final": logged_final,
        "reproduction": reproduction,
        "sampling": {
            "prompt": args.prompt,
            "gen_tokens": args.gen_tokens,
            "temperature": args.temperature,
            "samples": samples,
        },
        "elapsed_s": time.perf_counter() - started,
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"eval_{timestamp:%Y%m%d-%H%M%S}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"\nreport: {report_path}", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
