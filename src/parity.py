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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.cache import ModelCache, cached_forward
from src.fsm import FSM, FSMConfig, FSMReservoir, ReservoirConfig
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


def build_reference_models(
    args: argparse.Namespace,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[GPT, GPT, FSM, FSMReservoir]:
    torch.manual_seed(args.seed)
    gpt_manual = GPT(
        Config(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            attn_impl="manual",
        )
    )
    gpt_sdpa = GPT(
        Config(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            attn_impl="sdpa",
        )
    )
    gpt_sdpa.load_state_dict(gpt_manual.state_dict())

    torch.manual_seed(args.seed)
    fsm_quadratic = FSM(
        FSMConfig(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_scales=args.fsm_scales,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
            attn_impl="quadratic",
        )
    )

    torch.manual_seed(args.seed)
    reservoir_matmul = FSMReservoir(
        ReservoirConfig(
            vocab_size=vocab_size,
            block_size=args.block_size,
            n_scales=args.fsm_scales,
            feature_dim=args.reservoir_feature_dim,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
            reservoir_seed=args.reservoir_seed,
            feature_impl="matmul",
        )
    )

    def move(model: torch.nn.Module) -> torch.nn.Module:
        return model.to(device=device, dtype=dtype).eval()

    return (
        move(gpt_manual),
        move(gpt_sdpa),
        move(fsm_quadratic),
        move(reservoir_matmul),
    )


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=(
            "gpt-sdpa",
            "fsm-chunkwise",
            "fsm-r-scan",
            "gpt-cache",
            "fsm-cache",
            "hybrid-cache",
        ),
        default=[
            "gpt-sdpa",
            "fsm-chunkwise",
            "fsm-r-scan",
            "gpt-cache",
            "fsm-cache",
            "hybrid-cache",
        ],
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
    parser.add_argument("--reservoir-feature-dim", type=int, default=8)
    parser.add_argument("--reservoir-seed", type=int, default=1337)
    parser.add_argument(
        "--chunk-sizes",
        nargs="+",
        type=int,
        default=[1, 4, 8, 0],
        help="FSM/reservoir chunk sizes; 0 or > seq-len means full sequence",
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

    gpt_manual, gpt_sdpa, fsm_quadratic, reservoir_matmul = (
        build_reference_models(args, len(tokenizer.stoi), device, dtype)
    )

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
        f"gpt: {gpt_sdpa.describe()} | {gpt_sdpa.num_parameters():,} params | "
        f"fsm: {fsm_quadratic.describe()} | "
        f"{fsm_quadratic.num_parameters():,} params | "
        f"fsm-r: {reservoir_matmul.describe()} | "
        f"{reservoir_matmul.num_parameters():,} params",
        flush=True,
    )

    def chunk_sizes() -> list[int]:
        sizes: list[int] = []
        for requested in args.chunk_sizes:
            chunk_size = args.seq_len if requested <= 0 else min(
                requested, args.seq_len
            )
            if chunk_size not in sizes:
                sizes.append(chunk_size)
        return sizes

    def fsm_candidate(chunk_size: int) -> FSM:
        model = FSM(
            FSMConfig(
                vocab_size=len(tokenizer.stoi),
                block_size=args.block_size,
                n_layer=args.n_layer,
                n_head=args.n_head,
                n_embd=args.n_embd,
                n_scales=args.fsm_scales,
                decay_min=args.fsm_decay_min,
                decay_max=args.fsm_decay_max,
                attn_impl="chunkwise",
                chunk_size=chunk_size,
            )
        )
        model.load_state_dict(fsm_quadratic.state_dict())
        return model.to(device=device, dtype=dtype).eval()

    def reservoir_candidate(chunk_size: int) -> FSMReservoir:
        model = FSMReservoir(
            ReservoirConfig(
                vocab_size=len(tokenizer.stoi),
                block_size=args.block_size,
                n_scales=args.fsm_scales,
                feature_dim=args.reservoir_feature_dim,
                decay_min=args.fsm_decay_min,
                decay_max=args.fsm_decay_max,
                reservoir_seed=args.reservoir_seed,
                feature_impl="scan",
                feature_chunk_size=chunk_size,
            )
        )
        model.load_state_dict(reservoir_matmul.state_dict())
        return model.to(device=device, dtype=dtype).eval()

    comparisons: list[Comparison] = []
    with torch.no_grad():
        if "gpt-sdpa" in args.checks:
            manual_logits, _ = gpt_manual(idx)
            sdpa_logits, _ = gpt_sdpa(idx)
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
            quadratic_logits, _ = fsm_quadratic(idx)
            for chunk_size in chunk_sizes():
                label = "full" if chunk_size == args.seq_len else str(chunk_size)
                chunkwise_logits, _ = fsm_candidate(chunk_size)(idx)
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

        if "fsm-r-scan" in args.checks:
            matmul_logits, _ = reservoir_matmul(idx)
            for chunk_size in chunk_sizes():
                label = "full" if chunk_size == args.seq_len else str(chunk_size)
                scan_logits, _ = reservoir_candidate(chunk_size)(idx)
                comparisons.append(
                    compare_tensors(
                        f"fsm-r matmul vs scan logits (chunk={label})",
                        matmul_logits,
                        scan_logits,
                        args.atol,
                        args.rtol,
                        check_argmax=True,
                    )
                )

        if "gpt-cache" in args.checks:
            full_logits, _ = gpt_sdpa(idx)
            cache = ModelCache(gpt_sdpa)
            cached_steps = [
                cached_forward(gpt_sdpa, idx[:, step : step + 1], cache)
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
            full_logits, _ = fsm_quadratic(idx)
            cache = ModelCache(fsm_quadratic)
            cached_steps = [
                cached_forward(fsm_quadratic, idx[:, step : step + 1], cache)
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

        if "hybrid-cache" in args.checks:
            from src.hybrid import Hybrid, HybridConfig

            torch.manual_seed(args.seed)
            hybrid = Hybrid(
                HybridConfig(
                    vocab_size=len(tokenizer.stoi),
                    block_size=args.block_size,
                    n_layer=args.n_layer,
                    n_head=args.n_head,
                    n_embd=args.n_embd,
                    n_scales=args.fsm_scales,
                    decay_min=args.fsm_decay_min,
                    decay_max=args.fsm_decay_max,
                    pattern="1:3",
                    attn_impl="chunkwise",
                    chunk_size=min(64, args.seq_len),
                )
            ).to(device=device, dtype=dtype).eval()
            full_logits, _ = hybrid(idx)
            cache = ModelCache(hybrid)
            cached_steps = [
                cached_forward(hybrid, idx[:, step : step + 1], cache)
                for step in range(idx.shape[1])
            ]
            comparisons.append(
                compare_tensors(
                    "hybrid cached vs full-forward logits",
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
            "reservoir_feature_dim": args.reservoir_feature_dim,
            "reservoir_seed": args.reservoir_seed,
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
