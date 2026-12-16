"""Run and aggregate the GPT vs Fractal Synaptic Matrix comparison matrix.

Each variant/seed is trained with the same data, tokenizer, context length,
batch size, step count, and optimizer. The runner then evaluates the checkpoint
and records train, inference, and generation benchmarks before writing a
JSON/Markdown comparison under reports/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "compare"
DEFAULT_REPORT_DIR = ROOT / "reports"
DEFAULT_LOG_DIR = ROOT / "logs"

VARIANTS: dict[str, dict[str, Any]] = {
    "gpt": {"arch": "gpt", "extra": ["--gpt-attn", "sdpa"]},
    "gpt-manual": {"arch": "gpt", "extra": ["--gpt-attn", "manual"]},
    "gpt-sdpa": {"arch": "gpt", "extra": ["--gpt-attn", "sdpa"]},
    "fsm-la": {
        "arch": "fsm-la",
        "extra": [
            "--fsm-scales",
            "4",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
        ],
    },
    "fsm-la-chunk": {
        "arch": "fsm-la",
        "extra": [
            "--fsm-scales",
            "4",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
        ],
    },
    "fsm-la-quadratic": {
        "arch": "fsm-la",
        "extra": [
            "--fsm-scales",
            "4",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--fsm-attn",
            "quadratic",
        ],
    },
    "fsm-la-k1": {
        "arch": "fsm-la",
        "extra": [
            "--fsm-scales",
            "1",
            "--fsm-decay-min",
            "0.99",
            "--fsm-decay-max",
            "1.0",
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
        ],
    },
    "gpt-hybrid-1-1": {
        "arch": "gpt-hybrid",
        "extra": [
            "--hybrid-pattern",
            "1:1",
            "--fsm-scales",
            "4",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
        ],
    },
    "gpt-hybrid-1-3": {
        "arch": "gpt-hybrid",
        "extra": [
            "--hybrid-pattern",
            "1:3",
            "--fsm-scales",
            "4",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
        ],
    },
    "fsm-r": {
        "arch": "fsm-r",
        "extra": [
            "--fsm-scales",
            "4",
            "--fsm-feature-dim",
            "8",
            "--fsm-decay-min",
            "0.5",
            "--fsm-decay-max",
            "0.99",
            "--reservoir-feature-chunk-size",
            "128",
        ],
    },
    "lru": {
        "arch": "lru",
        "extra": ["--ssm-expand", "2", "--ssm-chunk-size", "16"],
    },
    "gla": {
        "arch": "gla",
        "extra": ["--ssm-expand", "2", "--ssm-chunk-size", "16"],
    },
    "recursive": {
        "arch": "recursive",
        "extra": [
            "--recursive-blocks",
            "2",
            "--recursive-steps",
            "4",
        ],
    },
    "fractal": {
        "arch": "fractal",
        "extra": [
            "--fractal-blocks",
            "1",
            "--fractal-chunk-size",
            "16",
        ],
    },
    "vsa": {
        "arch": "vsa",
        "extra": [
            "--vsa-scales",
            "4",
            "--vsa-feature-dim",
            "16",
            "--vsa-readout-hidden",
            "64",
            "--vsa-chunk-size",
            "16",
        ],
    },
    "nca": {
        "arch": "nca",
        "extra": ["--nca-steps", "4", "--nca-kernel", "3"],
    },
    "mdlm": {
        "arch": "mdlm",
        "extra": [
            "--diffusion-mask-min",
            "0.05",
            "--diffusion-mask-max",
            "1.0",
            "--diffusion-sampling-steps",
            "32",
        ],
    },
    "byte-patch": {
        "arch": "byte-patch",
        "extra": ["--patch-size", "4"],
    },
    "byte-patch-t4": {
        "arch": "byte-patch",
        "extra": ["--patch-size", "4"],
    },
    "byte-patch-t2": {
        "arch": "byte-patch",
        "extra": ["--patch-size", "2"],
    },
    "byte-patch-t8": {
        "arch": "byte-patch",
        "extra": ["--patch-size", "8"],
    },
    "byte-patch-t16": {
        "arch": "byte-patch",
        "extra": ["--patch-size", "16"],
    },
    "mor-2": {
        "arch": "mor",
        "extra": ["--n-layer", "2", "--mor-recursions", "2"],
    },
    "mor-3": {
        "arch": "mor",
        "extra": ["--n-layer", "2", "--mor-recursions", "3"],
    },
    "mor-4": {
        "arch": "mor",
        "extra": ["--n-layer", "2", "--mor-recursions", "4"],
    },
    "mor-2x4": {
        "arch": "mor",
        "extra": ["--n-layer", "4", "--mor-recursions", "2"],
    },
    "gpt-2l": {
        "arch": "gpt",
        "extra": ["--gpt-attn", "sdpa", "--n-layer", "2"],
    },
    "gpt-3l": {
        "arch": "gpt",
        "extra": ["--gpt-attn", "sdpa", "--n-layer", "3"],
    },
    "recursive-1x4": {
        "arch": "recursive",
        "extra": ["--recursive-blocks", "1", "--recursive-steps", "4"],
    },
    "recursive-2x2": {
        "arch": "recursive",
        "extra": ["--recursive-blocks", "2", "--recursive-steps", "2"],
    },
    "lowrank-r32": {
        "arch": "lowrank",
        "extra": ["--lowrank-rank", "32"],
    },
    "lowrank-r16": {
        "arch": "lowrank",
        "extra": ["--lowrank-rank", "16"],
    },
    "lowrank-r8": {
        "arch": "lowrank",
        "extra": ["--lowrank-rank", "8"],
    },
    "mod-c33": {
        "arch": "mod",
        "extra": ["--mod-capacity", "0.34"],
    },
    "mod-c50": {
        "arch": "mod",
        "extra": ["--mod-capacity", "0.5"],
    },
    "mod-c75": {
        "arch": "mod",
        "extra": ["--mod-capacity", "0.75"],
    },
    "mod-all-c50": {
        "arch": "mod",
        "extra": ["--mod-capacity", "0.5", "--mod-all-layers"],
    },
    "value-residual": {
        "arch": "value-residual",
        "extra": ["--value-residual-mode", "residual"],
    },
    "local-conv5": {
        "arch": "local",
        "extra": [
            "--local-mode",
            "conv",
            "--local-conv-kernel",
            "5",
        ],
    },
    "local-bigram": {
        "arch": "local",
        "extra": ["--local-mode", "bigram", "--local-history", "1"],
    },
    "local-hist3": {
        "arch": "local",
        "extra": ["--local-mode", "bigram", "--local-history", "3"],
    },
    "local-both": {
        "arch": "local",
        "extra": ["--local-mode", "both", "--local-history", "1"],
    },
    "adam-1e3": {
        "arch": "gpt",
        "extra": ["--gpt-attn", "sdpa", "--learning-rate", "1e-3"],
    },
    "local-hist3-adam1e3": {
        "arch": "local",
        "extra": [
            "--local-mode",
            "bigram",
            "--local-history",
            "3",
            "--learning-rate",
            "1e-3",
        ],
    },
    "muon-gpt": {
        "arch": "gpt",
        "extra": [
            "--gpt-attn",
            "sdpa",
            "--optimizer",
            "muon",
            "--muon-lr",
            "0.01",
            "--muon-nesterov",
            "--learning-rate",
            "1e-3",
        ],
    },
    "muon-local-hist3": {
        "arch": "local",
        "extra": [
            "--local-mode",
            "bigram",
            "--local-history",
            "3",
            "--optimizer",
            "muon",
            "--muon-lr",
            "0.01",
            "--muon-nesterov",
            "--learning-rate",
            "1e-3",
        ],
    },
    "local-noattn": {
        "arch": "local",
        "extra": [
            "--local-mode",
            "bigram",
            "--local-history",
            "3",
            "--local-no-attention",
            "--learning-rate",
            "1e-3",
        ],
    },
    "muon-local-noattn": {
        "arch": "local",
        "extra": [
            "--local-mode",
            "bigram",
            "--local-history",
            "3",
            "--local-no-attention",
            "--optimizer",
            "muon",
            "--muon-lr",
            "0.01",
            "--muon-nesterov",
            "--learning-rate",
            "1e-3",
        ],
    },
    "local-lru-hist3": {
        "arch": "local-ssm",
        "extra": [
            "--local-ssm-kind",
            "lru",
            "--local-history",
            "3",
            "--learning-rate",
            "1e-3",
        ],
    },
    "local-gla-hist3": {
        "arch": "local-ssm",
        "extra": [
            "--local-ssm-kind",
            "gla",
            "--local-history",
            "3",
            "--learning-rate",
            "1e-3",
        ],
    },
    "nca-hist3": {
        "arch": "nca",
        "extra": ["--nca-history", "3", "--learning-rate", "1e-3"],
    },
    "muon-nca": {
        "arch": "nca",
        "extra": [
            "--optimizer",
            "muon",
            "--muon-lr",
            "0.01",
            "--muon-nesterov",
            "--learning-rate",
            "1e-3",
        ],
    },
    "muon-fsm-la": {
        "arch": "fsm-la",
        "extra": [
            "--fsm-attn",
            "chunkwise",
            "--fsm-chunk-size",
            "64",
            "--optimizer",
            "muon",
            "--muon-lr",
            "0.01",
            "--muon-nesterov",
            "--learning-rate",
            "1e-3",
        ],
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANTS),
        default=["gpt", "fsm-la", "fsm-r"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337])
    parser.add_argument("--stories", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--test-stories", type=int, default=500)
    parser.add_argument(
        "--tokenizer",
        choices=("char", "unicode", "bpe", "byte"),
        default="char",
        help="tokenizer used for every training run",
    )
    parser.add_argument("--bpe-vocab-size", type=int, default=16384)
    parser.add_argument("--bpe-min-frequency", type=int, default=1)
    parser.add_argument(
        "--data-unit",
        choices=("tokens", "bags"),
        default="tokens",
        help="tokens for ordinary next-token training; bags for TST",
    )
    parser.add_argument("--bag-size", type=int, default=4)
    parser.add_argument("--bag-ratio", type=float, default=0.3)
    parser.add_argument(
        "--bag-weight", choices=("uniform", "power"), default="uniform"
    )
    parser.add_argument(
        "--target-bpc",
        type=float,
        default=0.0,
        help="stop each run after the first validation BPC <= target; "
        "0 disables early stopping",
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--gen-tokens", type=int, default=200)
    parser.add_argument("--bench-gen-tokens", type=int, default=100)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="compute device passed through to every run",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="reuse existing checkpoints instead of retraining",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_command(command: list[str], log_path: Path, dry_run: bool) -> None:
    print("$ " + " ".join(command), flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def new_reports(before: set[Path], report_dir: Path, pattern: str) -> list[Path]:
    return sorted(set(report_dir.glob(pattern)) - before)


def find_bench_report(new_paths: list[Path], mode: str) -> Path:
    for path in reversed(new_paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("mode") == mode:
            return path
    raise RuntimeError(f"no new {mode} benchmark report found")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({run["variant"] for run in runs})
    summary: dict[str, Any] = {}
    for variant in variants:
        subset = [run for run in runs if run["variant"] == variant]
        entry: dict[str, Any] = {"seeds": [run["seed"] for run in subset]}
        for key in (
            "params",
            "test_bpc",
            "test_ppl",
            "train_tok_s",
            "inference_tok_s",
            "decode_tok_s",
        ):
            values = [float(run[key]) for run in subset if run.get(key) is not None]
            if not values:
                continue
            entry[key] = {
                "mean": statistics.mean(values),
                "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
        target_times = [
            float(run["target_time_s"])
            for run in subset
            if run.get("target_time_s") is not None
        ]
        if target_times:
            entry["target_time_s"] = {
                "mean": statistics.mean(target_times),
                "std": statistics.pstdev(target_times) if len(target_times) > 1 else 0.0,
                "n": len(target_times),
            }
        entry["target_reached"] = sum(
            1 for run in subset if run.get("target_reached")
        )
        entry["n_runs"] = len(subset)
        summary[variant] = entry
    return summary


def format_cell(entry: dict[str, Any] | None, digits: int = 4) -> str:
    if not entry:
        return "-"
    mean = entry["mean"]
    std = entry["std"]
    if entry["n"] > 1:
        return f"{mean:.{digits}f} ± {std:.{digits}f}"
    return f"{mean:.{digits}f}"


def write_markdown(
    path: Path,
    runs: list[dict[str, Any]],
    summary: dict[str, Any],
    timestamp: datetime,
    settings: dict[str, Any],
) -> None:
    tokenizer = settings.get("tokenizer", "char")
    actual_vocab = next(
        (run.get("vocab_size") for run in runs if run.get("vocab_size")), None
    )
    if tokenizer == "bpe" and actual_vocab is not None:
        bpe_note = f", BPE vocab {actual_vocab:,}"
    elif tokenizer == "bpe":
        bpe_note = f", BPE target vocab {settings['bpe_vocab_size']:,}"
    else:
        bpe_note = ""
    target = float(settings.get("target_bpc", 0.0))
    data_note = (
        f", bags s={settings['bag_size']} r={settings['bag_ratio']}"
        if settings.get("data_unit", "tokens") == "bags"
        else ""
    )
    lines = [
        "# GPT vs Fractal Synaptic Matrix",
        "",
        f"Generated: {timestamp.isoformat(timespec='seconds')}",
        "",
        (
            f"Same {settings['stories']:,}-story slice, {tokenizer} tokenizer"
            f"{bpe_note}{data_note}, context {settings['block_size']}, "
            f"batch {settings['batch_size']}, {settings['steps']:,} steps."
        ),
        "",
    ]
    if target > 0.0:
        lines.extend(
            [f"Target validation BPC: {target:.4f}.", ""]
        )
    lines.extend(
        [
            "| variant | seeds | params | test BPC | test tok PPL | train tok/s | inference tok/s | decode tok/s | target time |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for variant, entry in summary.items():
        seeds = ", ".join(str(seed) for seed in entry["seeds"])
        params = entry.get("params", {}).get("mean")
        params_text = f"{params / 1e6:.3f}M" if params else "-"
        target_text = "-"
        if target > 0.0:
            target_text = (
                f"{format_cell(entry.get('target_time_s'), 1)} "
                f"({entry.get('target_reached', 0)}/{entry.get('n_runs', 0)})"
            )
        lines.append(
            f"| {variant} | {seeds} | {params_text} | "
            f"{format_cell(entry.get('test_bpc'))} | "
            f"{format_cell(entry.get('test_ppl'), 2)} | "
            f"{format_cell(entry.get('train_tok_s'), 0)} | "
            f"{format_cell(entry.get('inference_tok_s'), 0)} | "
            f"{format_cell(entry.get('decode_tok_s'), 1)} | "
            f"{target_text} |"
        )
    lines.extend(
        [
            "",
            "Per-run details:",
            "",
            "| variant | seed | train loss | val loss | test loss | test BPC | target step | target time | target text tokens | checkpoint |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in runs:
        target_step = (
            str(run["target_step"]) if run.get("target_step") is not None else "-"
        )
        target_time = (
            f"{run['target_time_s']:.1f}s"
            if run.get("target_time_s") is not None
            else "-"
        )
        target_text_tokens = (
            f"{run['target_text_tokens']:,}"
            if run.get("target_text_tokens") is not None
            else "-"
        )
        lines.append(
            f"| {run['variant']} | {run['seed']} | "
            f"{run['train_loss']:.4f} | {run['val_loss']:.4f} | "
            f"{run['test_loss']:.4f} | {run['test_bpc']:.4f} | "
            f"{target_step} | {target_time} | {target_text_tokens} | "
            f"{run['checkpoint_bytes'] / 1024:.1f} KiB |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if args.stories < 2:
        raise SystemExit("--stories must be at least 2")
    if args.steps < 1 or args.eval_every < 1 or args.batch < 1:
        raise SystemExit("steps, eval interval, and batch must be positive")
    if args.threads < 0:
        raise SystemExit("--threads must be non-negative (0 means auto)")
    if args.bpe_vocab_size < 256:
        raise SystemExit("--bpe-vocab-size must be at least 256")
    if args.bpe_min_frequency < 1:
        raise SystemExit("--bpe-min-frequency must be positive")
    if args.target_bpc < 0.0:
        raise SystemExit("--target-bpc must be non-negative (0 disables)")
    if args.bag_size < 1:
        raise SystemExit("--bag-size must be positive")
    if not 0.0 <= args.bag_ratio <= 1.0:
        raise SystemExit("--bag-ratio must be between 0 and 1")
    if args.data_unit == "bags" and args.bag_ratio > 0.0:
        supported = {
            "gpt",
            "fsm-la",
            "gpt-hybrid",
            "lru",
            "gla",
            "recursive",
            "fractal",
            "nca",
        }
        unsupported = [
            variant
            for variant in args.variants
            if VARIANTS[variant]["arch"] not in supported
        ]
        if unsupported:
            raise SystemExit(
                f"--data-unit bags is not supported for: {', '.join(unsupported)}"
            )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    runs: list[dict[str, Any]] = []

    for variant in args.variants:
        spec = VARIANTS[variant]
        for seed in args.seeds:
            checkpoint = args.checkpoint_dir / f"{variant}_s{seed}.pt"
            log_path = args.log_dir / f"compare_{variant}_s{seed}.log"
            print(f"\n=== {variant} seed {seed} ===", flush=True)

            if not (args.skip_train and checkpoint.exists()):
                command = [
                    sys.executable,
                    "-m",
                    "src.pipeline",
                    "--arch",
                    spec["arch"],
                    "--stories",
                    str(args.stories),
                    "--steps",
                    str(args.steps),
                    "--eval-every",
                    str(args.eval_every),
                    "--batch",
                    str(args.batch),
                    "--block-size",
                    str(args.block_size),
                    "--tokenizer",
                    args.tokenizer,
                    "--bpe-vocab-size",
                    str(args.bpe_vocab_size),
                    "--bpe-min-frequency",
                    str(args.bpe_min_frequency),
                    "--target-bpc",
                    str(args.target_bpc),
                    "--data-unit",
                    args.data_unit,
                    "--bag-size",
                    str(args.bag_size),
                    "--bag-ratio",
                    str(args.bag_ratio),
                    "--bag-weight",
                    args.bag_weight,
                    "--threads",
                    str(args.threads),
                    "--device",
                    args.device,
                    "--seed",
                    str(seed),
                    "--out",
                    str(checkpoint),
                    *spec["extra"],
                ]
                run_command(command, log_path, args.dry_run)
            elif not checkpoint.exists():
                raise SystemExit(
                    f"--skip-train requested but checkpoint is missing: {checkpoint}"
                )

            if args.dry_run:
                continue

            eval_before = set(args.report_dir.glob("eval_*.json"))
            eval_command = [
                sys.executable,
                "-m",
                "src.evaluate",
                "--checkpoint",
                str(checkpoint),
                "--stories",
                str(args.stories),
                "--batch",
                str(args.batch),
                "--eval-batches",
                str(args.eval_batches),
                "--seed",
                str(seed),
                "--test-stories",
                str(args.test_stories),
                "--samples",
                str(args.samples),
                "--gen-tokens",
                str(args.gen_tokens),
                "--threads",
                str(args.threads),
                "--device",
                args.device,
                "--report-dir",
                str(args.report_dir),
            ]
            run_command(eval_command, log_path, args.dry_run)
            eval_reports = new_reports(eval_before, args.report_dir, "eval_*.json")
            if not eval_reports:
                raise RuntimeError(f"no evaluation report produced for {variant}")
            eval_path = eval_reports[-1]

            bench_paths: dict[str, Path] = {}
            for mode in ("train", "inference"):
                bench_before = set(args.report_dir.glob("bench_*.json"))
                bench_command = [
                    sys.executable,
                    "-m",
                    "src.bench",
                    "--checkpoint",
                    str(checkpoint),
                    "--mode",
                    mode,
                    "--batch",
                    str(args.batch),
                    "--iters",
                    str(args.iters),
                    "--warmup",
                    str(args.warmup),
                    "--threads",
                    str(args.threads),
                    "--device",
                    args.device,
                    "--report-dir",
                    str(args.report_dir),
                ]
                run_command(bench_command, log_path, args.dry_run)
                bench_paths[mode] = find_bench_report(
                    new_reports(bench_before, args.report_dir, "bench_*.json"),
                    mode,
                )

            generate_before = set(args.report_dir.glob("bench_*.json"))
            generate_command = [
                sys.executable,
                "-m",
                "src.bench",
                "--checkpoint",
                str(checkpoint),
                "--mode",
                "generate",
                "--gen-tokens",
                str(args.bench_gen_tokens),
                "--threads",
                str(args.threads),
                "--device",
                args.device,
                "--report-dir",
                str(args.report_dir),
            ]
            run_command(generate_command, log_path, args.dry_run)
            bench_paths["generate"] = find_bench_report(
                new_reports(generate_before, args.report_dir, "bench_*.json"),
                "generate",
            )

            evaluation = load_json(eval_path)
            train_bench = load_json(bench_paths["train"])
            inference_bench = load_json(bench_paths["inference"])
            generate_bench = load_json(bench_paths["generate"])
            splits = evaluation["splits"]
            train_metrics = splits["train"]
            val_metrics = splits["val"]
            test_metrics = splits.get("test")
            if test_metrics is None:
                raise RuntimeError(f"no test split in {eval_path}")

            history = evaluation.get("history") or []
            target_record = None
            if args.target_bpc > 0.0:
                for record in history:
                    if record.get("phase", "tokens") != "tokens":
                        continue
                    if record.get("val_bpc", float("inf")) <= args.target_bpc:
                        target_record = record
                        break
            target_reached = target_record is not None
            target_step = int(target_record["step"]) if target_record else None
            target_time_s = (
                float(target_record["elapsed_s"]) if target_record else None
            )
            target_tokens = (
                int(
                    target_record.get(
                        "model_tokens_seen",
                        target_step * args.batch * args.block_size,
                    )
                )
                if target_record
                else None
            )
            target_text_tokens = (
                int(target_record.get("text_tokens_seen", 0))
                if target_record
                else None
            )
            tokenizer_info = evaluation.get("tokenizer") or {}

            runs.append(
                {
                    "variant": variant,
                    "variant_args": spec["extra"],
                    "seed": seed,
                    "arch": evaluation.get("arch"),
                    "device": evaluation.get("device"),
                    "device_name": evaluation.get("device_name"),
                    "config": evaluation["config"],
                    "params": evaluation["params"],
                    "tokenizer": tokenizer_info.get("kind"),
                    "vocab_size": tokenizer_info.get("vocab_size"),
                    "target_bpc": args.target_bpc,
                    "target_reached": target_reached,
                    "target_step": target_step,
                    "target_time_s": target_time_s,
                    "target_tokens": target_tokens,
                    "target_text_tokens": target_text_tokens,
                    "data_unit": args.data_unit,
                    "bag_size": args.bag_size,
                    "bag_ratio": args.bag_ratio,
                    "bag_weight": args.bag_weight,
                    "checkpoint": str(checkpoint),
                    "checkpoint_bytes": evaluation["checkpoint_bytes"],
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["loss"],
                    "test_loss": test_metrics["loss"],
                    "test_bpc": test_metrics["bits_per_char"],
                    "test_ppl": test_metrics["perplexity"],
                    "train_tok_s": train_bench["tok_per_s"],
                    "inference_tok_s": inference_bench["tok_per_s"],
                    "decode_tok_s": generate_bench["tok_per_s"],
                    "eval_report": str(eval_path),
                    "bench_reports": {
                        mode: str(path) for mode, path in bench_paths.items()
                    },
                }
            )
            print(
                f"  test BPC {test_metrics['bits_per_char']:.4f} | "
                f"vocab {tokenizer_info.get('vocab_size', '?')} | "
                f"train {train_bench['tok_per_s']:,.0f} tok/s | "
                f"decode {generate_bench['tok_per_s']:,.1f} tok/s"
                + (
                    f" | target step {target_step} ({target_time_s:.1f}s)"
                    if target_reached
                    else " | target not reached"
                ),
                flush=True,
            )

    if args.dry_run:
        print("\ndry run complete", flush=True)
        return

    if not runs:
        raise SystemExit("no runs completed")

    timestamp = datetime.now().astimezone()
    summary = aggregate(runs)
    report = {
        "schema_version": 1,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "elapsed_s": time.perf_counter() - started,
        "settings": {
            "stories": args.stories,
            "steps": args.steps,
            "eval_every": args.eval_every,
            "batch_size": args.batch,
            "block_size": args.block_size,
            "eval_batches": args.eval_batches,
            "test_stories": args.test_stories,
            "tokenizer": args.tokenizer,
            "bpe_vocab_size": args.bpe_vocab_size,
            "bpe_min_frequency": args.bpe_min_frequency,
            "data_unit": args.data_unit,
            "bag_size": args.bag_size,
            "bag_ratio": args.bag_ratio,
            "bag_weight": args.bag_weight,
            "target_bpc": args.target_bpc,
            "threads": args.threads,
            "device": args.device,
        },
        "runs": runs,
        "summary": summary,
    }
    json_path = args.report_dir / f"compare_{timestamp:%Y%m%d-%H%M%S}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_markdown(md_path, runs, summary, timestamp, report["settings"])
    print(f"\nreport: {json_path}", flush=True)
    print(f"table:  {md_path}", flush=True)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
