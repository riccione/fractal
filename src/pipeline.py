"""Minimal GPT pipeline for a TinyStories slice.

Everything runs on CPU in FP32. The script streams a small range of the
TinyStories text file, caches it locally, trains a small decoder-only
transformer with either a character-level or byte-level BPE tokenizer,
evaluates fixed batches, checkpoints weights + tokenizer + config together,
and samples from a prompt.
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.bags import (
    bag_logits,
    bag_mce_loss,
    estimate_bag_loss,
    make_bag_batch,
    make_bag_eval_batches,
)
from src.cache import generate_with_cache
from src.diffusion import DiffusionConfig, MaskedDiffusionLM
from src.fractal import FractalConfig, FractalHierarchy
from src.fsm import FSM, FSMConfig, FSMReservoir, ReservoirConfig
from src.local_gpt import LocalConfig, LocalGPT
from src.local_ssm import LocalSSM, LocalSSMConfig
from src.lowrank import LowRankConfig, LowRankGPT
from src.mod import MoD, MoDConfig
from src.mor import MoR, MoRConfig
from src.nca import NCA, NCAConfig
from src.optim import build_muon_optimizers
from src.patch_model import BytePatchLM, PatchConfig
from src.recursive import RecursiveConfig, RecursiveGPT
from src.runtime import (
    configure_runtime,
    device_label,
    resolve_arch_device,
    resolve_device,
)
from src.ssm import SSM, SSMConfig
from src.tokenizer import (
    ByteTokenizer,
    CharTokenizer,
    Tokenizer,
    tokenizer_payload,
    train_bpe_cached,
)
from src.value_residual import ValueResidualConfig, ValueResidualGPT
from src.vsa import VSA, VSAConfig

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
DEFAULT_DATA_PATH = DATA_DIR / "tinystories_slice.txt"

DATASET_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/"
    "resolve/main/TinyStories-train.txt"
)
DATASET_SEPARATOR = "<|endoftext|>"
SLICE_BYTES = 3 * 1024 * 1024

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class Config:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.0
    bias: bool = True
    attn_impl: str = "sdpa"

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.attn_impl not in ("manual", "sdpa"):
            raise ValueError("attn_impl must be 'manual' or 'sdpa'")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.attn_impl = config.attn_impl
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = config.dropout
        mask = torch.tril(
            torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        )
        self.register_buffer(
            "mask",
            mask.view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        query, key, value = self.qkv(x).split(channels, dim=2)
        query = query.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        if self.attn_impl == "sdpa":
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
        else:
            attention = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
            attention = attention.masked_fill(
                ~self.mask[:, :, :steps, :steps], float("-inf")
            )
            attention = F.softmax(attention, dim=-1)
            attention = F.dropout(
                attention, p=self.dropout, training=self.training
            )
            out = attention @ value
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    mixer_kind = "gpt"

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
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
        # Weight tying must happen after initialization so the shared tensor
        # is initialized once, as the token embedding.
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
        return f"{self.cfg.n_layer}L/{self.cfg.n_head}H/{self.cfg.n_embd}d"

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        _, steps = idx.shape
        if steps > self.cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        return self.dropout(self.wte(idx) + self.wpe(positions))

    def embed_bags(self, bags: torch.Tensor) -> torch.Tensor:
        _, positions, _ = bags.shape
        if positions > self.cfg.block_size:
            raise ValueError("bag sequence is longer than block_size")
        x = self.wte(bags).mean(dim=2)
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


def build_model(arch: str, config: dict[str, Any]) -> nn.Module:
    if arch == "gpt":
        return GPT(Config(**config))
    if arch == "fsm-la":
        return FSM(FSMConfig(**config))
    if arch == "fsm-r":
        return FSMReservoir(ReservoirConfig(**config))
    if arch == "gpt-hybrid":
        from src.hybrid import Hybrid, HybridConfig

        return Hybrid(HybridConfig(**config))
    if arch in ("lru", "gla"):
        resolved = dict(config)
        resolved["kind"] = arch
        return SSM(SSMConfig(**resolved))
    if arch == "recursive":
        return RecursiveGPT(RecursiveConfig(**config))
    if arch == "fractal":
        return FractalHierarchy(FractalConfig(**config))
    if arch == "vsa":
        return VSA(VSAConfig(**config))
    if arch == "nca":
        return NCA(NCAConfig(**config))
    if arch == "mor":
        return MoR(MoRConfig(**config))
    if arch == "lowrank":
        return LowRankGPT(LowRankConfig(**config))
    if arch == "mod":
        return MoD(MoDConfig(**config))
    if arch == "local":
        return LocalGPT(LocalConfig(**config))
    if arch == "local-ssm":
        return LocalSSM(LocalSSMConfig(**config))
    if arch == "value-residual":
        return ValueResidualGPT(ValueResidualConfig(**config))
    if arch == "byte-patch":
        return BytePatchLM(PatchConfig(**config))
    if arch == "mdlm":
        return MaskedDiffusionLM(DiffusionConfig(**config))
    raise ValueError(f"unknown architecture: {arch}")


def fetch_slice(path: Path = DEFAULT_DATA_PATH, nbytes: int = SLICE_BYTES) -> str:
    """Return a cached text slice, fetching only the requested byte range."""
    if path.exists():
        cached = path.read_text(encoding="utf-8", errors="ignore")
        if cached:
            return cached

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        DATASET_URL,
        headers={
            "Range": f"bytes=0-{nbytes - 1}",
            "User-Agent": "fractal-tinystories-verification/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            content_range = response.headers.get("Content-Range")
            payload = response.read(nbytes)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"failed to fetch {DATASET_URL}: {exc}") from exc

    if status not in (200, 206):
        raise RuntimeError(f"unexpected HTTP {status} for {DATASET_URL}")
    if len(payload) != nbytes:
        raise RuntimeError(
            f"expected {nbytes:,} bytes, received {len(payload):,} "
            f"(HTTP {status}, range={content_range or 'ignored'})"
        )

    text = payload.decode("utf-8", errors="ignore")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    print(
        f"data: HTTP {status}, {len(payload):,} bytes, "
        f"range={content_range or 'ignored'} -> {path}",
        flush=True,
    )
    return text


def extract_stories(text: str, limit: int | None = None) -> list[str]:
    """Split on the dataset separator and drop an incomplete trailing story.

    If limit is None, return every complete story in the slice.
    """
    if text.endswith(DATASET_SEPARATOR):
        complete = text
    elif DATASET_SEPARATOR in text:
        complete = text.rsplit(DATASET_SEPARATOR, 1)[0]
    else:
        complete = text

    stories = [part.strip() for part in complete.split(DATASET_SEPARATOR)]
    stories = [story for story in stories if story]
    if limit is None:
        return stories
    if len(stories) < limit:
        raise RuntimeError(
            f"slice contains {len(stories):,} complete stories, need {limit:,}; "
            "increase SLICE_BYTES"
        )
    return stories[:limit]


def split_stories(
    stories: Sequence[str], val_fraction: float
) -> tuple[list[str], list[str]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    n_val = max(1, round(len(stories) * val_fraction))
    n_val = min(n_val, len(stories) - 1)
    return list(stories[:-n_val]), list(stories[-n_val:])


def join_stories(stories: Sequence[str]) -> str:
    return "\n\n".join(stories) + "\n\n"


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
) -> Batch:
    if data.numel() <= block_size:
        raise ValueError("dataset is too short for the requested block_size")
    starts = torch.randint(
        0, data.numel() - block_size, (batch_size,), generator=generator
    )
    offsets = starts.tolist()
    x = torch.stack([data[start : start + block_size] for start in offsets])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in offsets])
    return x, y


def make_eval_batches(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    n_batches: int,
    seed: int,
) -> list[Batch]:
    generator = torch.Generator().manual_seed(seed)
    return [
        get_batch(data, batch_size, block_size, generator) for _ in range(n_batches)
    ]


@torch.no_grad()
def estimate_loss(model: nn.Module, batches: Sequence[Batch]) -> float:
    model.eval()
    device = next(model.parameters()).device
    total = 0.0
    for x, y in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("model returned no loss")
        total += loss.item()
    return total / len(batches)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    tokenizer: Tokenizer,
    step: int,
    history: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    payload: dict[str, Any] = {
        "model_state": state,
        "arch": getattr(model, "arch", "gpt"),
        "config": asdict(model.cfg),
        **tokenizer_payload(tokenizer),
        "step": step,
        "history": history,
        "torch_version": str(torch.__version__),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path.stat().st_size


def sample_text(
    model: nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    if not prompt:
        raise ValueError("prompt must not be empty")
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt).unsqueeze(0).to(device)
    model.eval()
    output = model.generate(prompt_ids, max_new_tokens, temperature)
    return tokenizer.decode(output[0].tolist())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument(
        "--mor-recursions",
        type=int,
        default=2,
        help="recursion depth for --arch mor",
    )
    parser.add_argument(
        "--lowrank-rank",
        type=int,
        default=16,
        help="bottleneck rank for --arch lowrank",
    )
    parser.add_argument(
        "--mod-capacity",
        type=float,
        default=0.5,
        help="fraction of tokens processed per routed layer for --arch mod",
    )
    parser.add_argument(
        "--mod-all-layers",
        action="store_true",
        help="route the first layer too instead of keeping it dense",
    )
    parser.add_argument(
        "--local-mode",
        choices=("none", "conv", "bigram", "both"),
        default="bigram",
        help="local feature branch for --arch local",
    )
    parser.add_argument(
        "--local-history",
        type=int,
        default=1,
        help="number of previous tokens to embed for --arch local",
    )
    parser.add_argument(
        "--local-conv-kernel",
        type=int,
        default=3,
        help="causal depthwise convolution kernel for --arch local",
    )
    parser.add_argument(
        "--local-bigram-bias",
        action="store_true",
        help="add a learned previous-token logit bias for --arch local",
    )
    parser.add_argument(
        "--local-no-attention",
        action="store_true",
        help="drop the attention branch from --arch local",
    )
    parser.add_argument(
        "--local-ssm-kind",
        choices=("lru", "gla"),
        default="lru",
        help="recurrent block kind for --arch local-ssm",
    )
    parser.add_argument(
        "--nca-history",
        type=int,
        default=0,
        help="previous-token embeddings for --arch nca",
    )
    parser.add_argument(
        "--value-residual-mode",
        choices=("residual", "shared"),
        default="residual",
        help="value mixing mode for --arch value-residual",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "muon"),
        default="adamw",
        help="optimizer; muon uses orthogonalized momentum on hidden matrices",
    )
    parser.add_argument(
        "--muon-lr",
        type=float,
        default=0.01,
        help="learning rate for the Muon parameter group",
    )
    parser.add_argument(
        "--muon-nesterov",
        action="store_true",
        help="use Nesterov momentum in Muon",
    )
    parser.add_argument(
        "--muon-ns-steps",
        type=int,
        default=5,
        help="Newton-Schulz iterations for Muon",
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
        help="model architecture; gpt is the baseline",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("char", "unicode", "bpe", "byte"),
        default="char",
        help="char/unicode is character-level; bpe is byte-level BPE; "
        "byte is raw UTF-8 bytes",
    )
    parser.add_argument(
        "--bpe-vocab-size",
        type=int,
        default=16384,
        help="target BPE vocabulary size when --tokenizer bpe",
    )
    parser.add_argument(
        "--bpe-min-frequency",
        type=int,
        default=1,
        help="minimum merge frequency when --tokenizer bpe",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=4,
        help="bytes per fixed patch for byte-patch",
    )
    parser.add_argument(
        "--target-bpc",
        type=float,
        default=0.0,
        help="stop after the first eval whose validation BPC is <= this value; "
        "0 disables early stopping",
    )
    parser.add_argument(
        "--data-unit",
        choices=("tokens", "bags"),
        default="tokens",
        help="tokens uses ordinary next-token prediction; bags uses "
        "Token Superposition Training followed by token recovery",
    )
    parser.add_argument(
        "--bag-size",
        type=int,
        default=4,
        help="number of contiguous base tokens per bag",
    )
    parser.add_argument(
        "--bag-ratio",
        type=float,
        default=0.3,
        help="fraction of steps spent in the bag/superposition phase",
    )
    parser.add_argument(
        "--bag-weight",
        choices=("uniform", "power"),
        default="uniform",
        help="target weighting within a bag",
    )
    parser.add_argument(
        "--gpt-attn",
        choices=("manual", "sdpa"),
        default="sdpa",
        help="GPT attention implementation",
    )
    parser.add_argument(
        "--fsm-attn",
        choices=("quadratic", "chunkwise"),
        default="chunkwise",
        help="FSM attention implementation",
    )
    parser.add_argument(
        "--fsm-chunk-size",
        type=int,
        default=64,
        help="chunk size for chunkwise FSM attention",
    )
    parser.add_argument(
        "--hybrid-pattern",
        default="1:1",
        help="GPT:FSM layer ratio for gpt-hybrid, e.g. 1:1 or 1:3",
    )
    parser.add_argument(
        "--reservoir-feature-chunk-size",
        type=int,
        default=128,
        help="chunk size for the reservoir feature scan",
    )
    parser.add_argument("--fsm-scales", type=int, default=4)
    parser.add_argument("--fsm-decay-min", type=float, default=0.5)
    parser.add_argument("--fsm-decay-max", type=float, default=0.99)
    parser.add_argument(
        "--fsm-no-pos-emb",
        action="store_true",
        help="disable learned position embeddings in fsm-la",
    )
    parser.add_argument(
        "--fsm-feature-dim",
        type=int,
        default=8,
        help="complex feature dimension per scale for fsm-r",
    )
    parser.add_argument("--reservoir-seed", type=int, default=1337)
    parser.add_argument("--ssm-expand", type=int, default=2)
    parser.add_argument("--ssm-chunk-size", type=int, default=16)
    parser.add_argument(
        "--recursive-blocks",
        type=int,
        default=2,
        help="unique transformer blocks in the recursive model",
    )
    parser.add_argument("--recursive-steps", type=int, default=4)
    parser.add_argument("--recursive-no-deep-supervision", action="store_true")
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
    parser.add_argument("--diffusion-mask-min", type=float, default=0.05)
    parser.add_argument("--diffusion-mask-max", type=float, default=1.0)
    parser.add_argument("--diffusion-sampling-steps", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=20)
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
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--gen-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=CHECKPOINT_DIR / "model.pt")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.stories < 2:
        raise SystemExit("--stories must be at least 2")
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    if args.eval_every < 1:
        raise SystemExit("--eval-every must be positive")
    if args.batch < 1:
        raise SystemExit("--batch must be positive")
    if args.eval_batches < 1:
        raise SystemExit("--eval-batches must be positive")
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
    if args.patch_size < 1:
        raise SystemExit("--patch-size must be positive")
    if args.mor_recursions < 1:
        raise SystemExit("--mor-recursions must be positive")
    if args.lowrank_rank < 1:
        raise SystemExit("--lowrank-rank must be positive")
    if args.arch == "lowrank" and args.lowrank_rank >= args.n_embd:
        raise SystemExit("--lowrank-rank must be smaller than --n-embd")
    if not 0.0 < args.mod_capacity <= 1.0:
        raise SystemExit("--mod-capacity must be in (0, 1]")
    if args.local_history < 1:
        raise SystemExit("--local-history must be positive")
    if args.local_conv_kernel < 2:
        raise SystemExit("--local-conv-kernel must be at least 2")
    if args.nca_history < 0:
        raise SystemExit("--nca-history must be non-negative")
    if args.muon_lr <= 0.0:
        raise SystemExit("--muon-lr must be positive")
    if args.muon_ns_steps < 1:
        raise SystemExit("--muon-ns-steps must be positive")
    if args.arch == "mor" and args.data_unit != "tokens":
        raise SystemExit("--arch mor does not support --data-unit bags")
    if not 0.0 <= args.bag_ratio <= 1.0:
        raise SystemExit("--bag-ratio must be between 0 and 1")
    if args.arch == "byte-patch":
        if args.tokenizer != "byte":
            raise SystemExit("--arch byte-patch requires --tokenizer byte")
        if args.data_unit != "tokens":
            raise SystemExit("--arch byte-patch does not support --data-unit bags")
        if args.block_size % args.patch_size != 0:
            raise SystemExit(
                "--block-size must be divisible by --patch-size for byte-patch"
            )
        if args.block_size // args.patch_size < 2:
            raise SystemExit(
                "--block-size must contain at least two byte patches"
            )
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
        if args.arch not in supported:
            raise SystemExit(
                f"--data-unit bags is not supported for {args.arch}; "
                f"choose one of {sorted(supported)}"
            )

    tst_steps = (
        round(args.steps * args.bag_ratio)
        if args.data_unit == "bags"
        else 0
    )
    no_recovery = tst_steps >= args.steps

    started = time.perf_counter()
    device = resolve_arch_device(resolve_device(args.device), args.arch)
    configure_runtime(args.seed, args.threads, device)

    raw_text = fetch_slice(args.data)
    stories = extract_stories(raw_text, args.stories)
    train_stories, val_stories = split_stories(stories, args.val_fraction)

    if args.tokenizer == "bpe":
        tokenizer = train_bpe_cached(
            join_stories(train_stories),
            vocab_size=args.bpe_vocab_size,
            min_frequency=args.bpe_min_frequency,
            cache_dir=DATA_DIR / "tokenizers",
        )
    elif args.tokenizer == "byte":
        tokenizer = ByteTokenizer()
    else:
        tokenizer = CharTokenizer.from_text(join_stories(stories))
    train_text = join_stories(train_stories)
    val_text = join_stories(val_stories)
    train_data = tokenizer.encode(train_text)
    val_data = tokenizer.encode(val_text)
    train_tokens_per_char = train_data.numel() / max(1, len(train_text))
    val_tokens_per_char = val_data.numel() / max(1, len(val_text))
    if args.tokenizer == "bpe" and tokenizer.vocab_size < args.bpe_vocab_size:
        print(
            f"warning: BPE vocab saturated at {tokenizer.vocab_size:,} "
            f"(requested {args.bpe_vocab_size:,}); use more data for a "
            "larger vocabulary",
            flush=True,
        )

    if args.arch == "gpt":
        config = Config(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            attn_impl=args.gpt_attn,
        )
        model = GPT(config)
    elif args.arch == "fsm-la":
        config = FSMConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_scales=args.fsm_scales,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
            use_pos_emb=not args.fsm_no_pos_emb,
            attn_impl=args.fsm_attn,
            chunk_size=args.fsm_chunk_size,
        )
        model = FSM(config)
    elif args.arch == "gpt-hybrid":
        from src.hybrid import Hybrid, HybridConfig

        config = HybridConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_scales=args.fsm_scales,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
            use_pos_emb=not args.fsm_no_pos_emb,
            pattern=args.hybrid_pattern,
            attn_impl=args.fsm_attn,
            chunk_size=args.fsm_chunk_size,
        )
        model = Hybrid(config)
    elif args.arch == "fsm-r":
        config = ReservoirConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_scales=args.fsm_scales,
            feature_dim=args.fsm_feature_dim,
            decay_min=args.fsm_decay_min,
            decay_max=args.fsm_decay_max,
            reservoir_seed=args.reservoir_seed,
            feature_impl="scan",
            feature_chunk_size=args.reservoir_feature_chunk_size,
        )
        model = FSMReservoir(config)
    elif args.arch in ("lru", "gla"):
        config = SSMConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_embd=args.n_embd,
            expand=args.ssm_expand,
            chunk_size=args.ssm_chunk_size,
            kind=args.arch,
        )
        model = SSM(config)
    elif args.arch == "recursive":
        config = RecursiveConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.recursive_blocks,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_recursions=args.recursive_steps,
            deep_supervision=not args.recursive_no_deep_supervision,
        )
        model = RecursiveGPT(config)
    elif args.arch == "mor":
        config = MoRConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_recursions=args.mor_recursions,
        )
        model = MoR(config)
    elif args.arch == "lowrank":
        config = LowRankConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            rank=args.lowrank_rank,
        )
        model = LowRankGPT(config)
    elif args.arch == "mod":
        config = MoDConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            capacity=args.mod_capacity,
            first_layer_dense=not args.mod_all_layers,
        )
        model = MoD(config)
    elif args.arch == "local":
        config = LocalConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            local_mode=args.local_mode,
            conv_kernel=args.local_conv_kernel,
            bigram_bias=args.local_bigram_bias,
            history=args.local_history,
            use_attention=not args.local_no_attention,
        )
        model = LocalGPT(config)
    elif args.arch == "local-ssm":
        config = LocalSSMConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_embd=args.n_embd,
            expand=args.ssm_expand,
            chunk_size=args.ssm_chunk_size,
            kind=args.local_ssm_kind,
            history=args.local_history,
        )
        model = LocalSSM(config)
    elif args.arch == "value-residual":
        config = ValueResidualConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            mode=args.value_residual_mode,
        )
        model = ValueResidualGPT(config)
    elif args.arch == "fractal":
        config = FractalConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.fractal_blocks,
            n_head=args.n_head,
            n_embd=args.n_embd,
            chunk_size=args.fractal_chunk_size,
        )
        model = FractalHierarchy(config)
    elif args.arch == "vsa":
        config = VSAConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_scales=args.vsa_scales,
            feature_dim=args.vsa_feature_dim,
            decay_min=args.vsa_decay_min,
            decay_max=args.vsa_decay_max,
            readout_hidden=args.vsa_readout_hidden,
            chunk_size=args.vsa_chunk_size,
        )
        model = VSA(config)
    elif args.arch == "nca":
        config = NCAConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_embd=args.n_embd,
            n_steps=args.nca_steps,
            kernel_size=args.nca_kernel,
            history=args.nca_history,
        )
        model = NCA(config)
    elif args.arch == "byte-patch":
        config = PatchConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            patch_size=args.patch_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
        )
        model = BytePatchLM(config)
    elif args.arch == "mdlm":
        config = DiffusionConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            mask_ratio_min=args.diffusion_mask_min,
            mask_ratio_max=args.diffusion_mask_max,
            sampling_steps=args.diffusion_sampling_steps,
        )
        model = MaskedDiffusionLM(config)
    else:
        raise SystemExit(f"unknown architecture: {args.arch}")
    model = model.to(device)
    parameter_count = model.num_parameters()

    print(
        f"device: {device_label(device)} | "
        f"cuda_available: {torch.cuda.is_available()} | "
        f"torch: {torch.__version__} | threads: {torch.get_num_threads()}",
        flush=True,
    )
    print(
        f"data: {len(raw_text):,} cached chars | stories: {len(stories):,} | "
        f"vocab: {config.vocab_size} | tokenizer: {tokenizer.kind}",
        flush=True,
    )
    print(
        f"split: {len(train_stories):,} train / {len(val_stories):,} val stories | "
        f"{train_data.numel():,} train tokens / {val_data.numel():,} val tokens | "
        f"{train_tokens_per_char:.3f} train tok/char",
        flush=True,
    )
    description = model.describe() if hasattr(model, "describe") else ""
    print(
        f"model: {parameter_count / 1e6:.3f}M params | arch {args.arch} | "
        f"{description} | ctx {config.block_size}",
        flush=True,
    )
    if args.data_unit == "bags" and tst_steps > 0:
        print(
            f"bags: size {args.bag_size} | superposition {tst_steps} steps | "
            f"recovery {args.steps - tst_steps} steps | "
            f"weight {args.bag_weight} | "
            f"text window {(config.block_size + 1) * args.bag_size} tokens",
            flush=True,
        )

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if args.optimizer == "muon":
        optimizers = build_muon_optimizers(
            model,
            lr=args.muon_lr,
            adam_lr=args.learning_rate,
            momentum=0.95,
            weight_decay=0.01,
            nesterov=args.muon_nesterov,
            ns_steps=args.muon_ns_steps,
        )
    else:
        decay_parameters = [
            parameter for parameter in trainable_parameters if parameter.dim() >= 2
        ]
        no_decay_parameters = [
            parameter for parameter in trainable_parameters if parameter.dim() < 2
        ]
        optimizers = [
            torch.optim.AdamW(
                [
                    {"params": decay_parameters, "weight_decay": 0.01},
                    {"params": no_decay_parameters, "weight_decay": 0.0},
                ],
                lr=args.learning_rate,
                betas=(0.9, 0.95),
            )
        ]

    train_eval_batches = make_eval_batches(
        train_data, args.batch, config.block_size, args.eval_batches, args.seed + 1
    )
    val_eval_batches = make_eval_batches(
        val_data, args.batch, config.block_size, args.eval_batches, args.seed + 2
    )
    train_generator = torch.Generator().manual_seed(args.seed)
    if no_recovery and args.target_bpc > 0.0:
        print(
            "warning: --bag-ratio leaves no recovery phase; "
            "--target-bpc will not trigger",
            flush=True,
        )
    bag_train_eval = (
        make_bag_eval_batches(
            train_data,
            args.batch,
            config.block_size,
            args.bag_size,
            args.eval_batches,
            args.seed + 1,
        )
        if tst_steps > 0
        else []
    )
    bag_val_eval = (
        make_bag_eval_batches(
            val_data,
            args.batch,
            config.block_size,
            args.bag_size,
            args.eval_batches,
            args.seed + 2,
        )
        if tst_steps > 0
        else []
    )
    bag_generator = torch.Generator().manual_seed(args.seed)
    text_tokens_seen = 0
    model_tokens_seen = 0
    model_tokens_per_step = (
        args.batch * (config.block_size // args.patch_size)
        if args.arch == "byte-patch"
        else args.batch * config.block_size
    )

    history: list[dict[str, Any]] = []
    target_reached = False
    target_step: int | None = None
    target_time_s: float | None = None
    model.train()
    training_started = time.perf_counter()

    for step in range(args.steps + 1):
        phase = (
            "bags"
            if step < tst_steps or no_recovery
            else "tokens"
        )
        if step % args.eval_every == 0 or step == args.steps:
            train_loss = estimate_loss(model, train_eval_batches)
            val_loss = estimate_loss(model, val_eval_batches)
            train_bpc = train_loss / math.log(2) * train_tokens_per_char
            val_bpc = val_loss / math.log(2) * val_tokens_per_char
            bag_train_loss: float | None = None
            bag_val_loss: float | None = None
            if phase == "bags":
                bag_train_loss = estimate_bag_loss(
                    model, bag_train_eval, args.bag_weight
                )
                bag_val_loss = estimate_bag_loss(
                    model, bag_val_eval, args.bag_weight
                )
            elapsed = time.perf_counter() - training_started
            if (
                phase == "tokens"
                and args.target_bpc > 0.0
                and val_bpc <= args.target_bpc
            ):
                target_reached = True
                target_step = step
                target_time_s = elapsed
            record: dict[str, Any] = {
                "step": step,
                "phase": phase,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_bpc": train_bpc,
                "val_bpc": val_bpc,
                "val_perplexity": math.exp(val_loss),
                "text_tokens_seen": text_tokens_seen,
                "model_tokens_seen": model_tokens_seen,
                "elapsed_s": elapsed,
            }
            if bag_train_loss is not None and bag_val_loss is not None:
                record.update(
                    {
                        "bag_train_loss": bag_train_loss,
                        "bag_val_loss": bag_val_loss,
                        "bag_train_bpc": bag_train_loss
                        / math.log(2)
                        * train_tokens_per_char,
                        "bag_val_bpc": bag_val_loss
                        / math.log(2)
                        * val_tokens_per_char,
                    }
                )
            history.append(record)
            if phase == "bags":
                print(
                    f"eval step {step:5d} | bags | "
                    f"bag_train {bag_train_loss:.4f} | "
                    f"bag_val {bag_val_loss:.4f} | "
                    f"text_tokens {text_tokens_seen:,} | "
                    f"{elapsed:7.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"eval step {step:5d} | tokens | train {train_loss:.4f} | "
                    f"val {val_loss:.4f} | val_bpc {val_bpc:.4f} | "
                    f"val_ppl {record['val_perplexity']:8.2f} | "
                    f"{elapsed:7.1f}s",
                    flush=True,
                )
            checkpoint_bytes = save_checkpoint(
                args.out,
                model,
                tokenizer,
                step,
                history,
                extra={
                    "target_bpc": args.target_bpc,
                    "target_reached": target_reached,
                    "target_step": target_step,
                    "target_time_s": target_time_s,
                    "tokens_seen": model_tokens_seen,
                    "text_tokens_seen": text_tokens_seen,
                    "data_unit": args.data_unit,
                    "bag_size": args.bag_size,
                    "bag_ratio": args.bag_ratio,
                    "bag_weight": args.bag_weight,
                    "tst_steps": tst_steps,
                    "phase": phase,
                    "tokenizer": tokenizer.kind,
                    "tokens_per_char": {
                        "train": train_tokens_per_char,
                        "val": val_tokens_per_char,
                    },
                },
            )
            print(
                f"  checkpoint: {args.out} ({checkpoint_bytes / 1024:.1f} KiB)",
                flush=True,
            )
            model.train()
            if target_reached:
                print(
                    f"  target BPC {args.target_bpc:.4f} reached at step {step} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )
                break

        if step == args.steps:
            break

        if phase == "bags":
            bag_batch = make_bag_batch(
                train_data,
                args.batch,
                config.block_size,
                args.bag_size,
                bag_generator,
            )
            x = bag_batch.inputs.to(device, non_blocking=True)
            y = bag_batch.targets.to(device, non_blocking=True)
            logits = bag_logits(model, x)
            loss = bag_mce_loss(logits, y, args.bag_weight)
            text_tokens_seen += (
                args.batch * (config.block_size + 1) * args.bag_size
            )
            model_tokens_seen += args.batch * config.block_size
        else:
            x, y = get_batch(
                train_data, args.batch, config.block_size, train_generator
            )
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("model returned no loss")
            text_tokens_seen += args.batch * config.block_size
            model_tokens_seen += model_tokens_per_step
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
        if not torch.isfinite(gradient_norm):
            raise RuntimeError(
                f"non-finite gradient norm at step {step}: {gradient_norm.item()}"
            )
        for optimizer in optimizers:
            optimizer.step()

        if step > 0 and step % 50 == 0:
            print(
                f"step {step:5d} | {phase} | batch loss {loss.item():.4f} | "
                f"grad_norm {gradient_norm.item():.3f} | "
                f"{time.perf_counter() - training_started:7.1f}s",
                flush=True,
            )

    training_wall = time.perf_counter() - training_started
    final = history[-1]
    if final.get("phase") == "bags":
        print(
            "warning: training ended in the superposition phase; "
            "the checkpoint is not a fully recovered next-token model",
            flush=True,
        )
    sample = sample_text(
        model, tokenizer, args.prompt, args.gen_tokens, args.temperature
    )
    print("\nsample:", flush=True)
    print(sample, flush=True)

    token_losses = [
        record["train_loss"]
        for record in history
        if record.get("phase") == "tokens"
    ]
    monotonic = all(
        later < earlier for earlier, later in itertools.pairwise(token_losses)
    )
    print("\nsummary:", flush=True)
    print(f"  initial_train_loss: {history[0]['train_loss']:.4f}", flush=True)
    print(f"  final_train_loss: {final['train_loss']:.4f}", flush=True)
    print(f"  final_val_loss: {final['val_loss']:.4f}", flush=True)
    print(f"  final_train_bpc: {final['train_bpc']:.4f}", flush=True)
    print(f"  final_val_bpc: {final['val_bpc']:.4f}", flush=True)
    print(f"  final_val_perplexity: {final['val_perplexity']:.2f}", flush=True)
    print(f"  train_loss_monotonic: {monotonic}", flush=True)
    print(f"  tokenizer: {tokenizer.kind} | vocab {config.vocab_size}", flush=True)
    print(
        f"  tokens_per_char: train {train_tokens_per_char:.4f} | "
        f"val {val_tokens_per_char:.4f}",
        flush=True,
    )
    print(
        f"  data_unit: {args.data_unit} | bag_size {args.bag_size} | "
        f"bag_ratio {args.bag_ratio:.2f} | tst_steps {tst_steps}",
        flush=True,
    )
    print(
        f"  text_tokens_seen: {text_tokens_seen:,} | "
        f"model_tokens_seen: {model_tokens_seen:,}",
        flush=True,
    )
    print(f"  target_bpc: {args.target_bpc:.4f}", flush=True)
    print(f"  target_reached: {target_reached}", flush=True)
    if target_reached:
        target_record = next(
            record
            for record in history
            if record.get("step") == target_step
        )
        print(f"  target_step: {target_step}", flush=True)
        print(f"  target_time_s: {target_time_s:.1f}", flush=True)
        print(
            f"  target_model_tokens: "
            f"{target_record['model_tokens_seen']:,}",
            flush=True,
        )
        print(
            f"  target_text_tokens: {target_record['text_tokens_seen']:,}",
            flush=True,
        )
    print(f"  training_wall_s: {training_wall:.1f}", flush=True)
    print(f"  total_wall_s: {time.perf_counter() - started:.1f}", flush=True)
    print(f"  checkpoint_bytes: {args.out.stat().st_size}", flush=True)


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
