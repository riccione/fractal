"""Tokenizer implementations.

``char`` keeps the historical character-level mapping.  ``bpe`` trains a
byte-level BPE model on the training text, so it can encode any UTF-8 text
without an unknown token.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

TokenizerState = dict[str, Any]


@dataclass(frozen=True, slots=True)
class CharTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]
    kind: str = "char"

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        chars = sorted(set(text))
        if not chars:
            raise ValueError("cannot build a tokenizer from empty text")
        stoi = {char: index for index, char in enumerate(chars)}
        itos = {index: char for char, index in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> torch.Tensor:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"unknown characters: {unknown!r}")
        return torch.tensor([self.stoi[char] for char in text], dtype=torch.long)

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[int(index)] for index in ids)

    def state_dict(self) -> TokenizerState:
        return {"kind": self.kind, "stoi": self.stoi, "itos": self.itos}

    @classmethod
    def from_state(cls, state: TokenizerState) -> CharTokenizer:
        return cls(stoi=state["stoi"], itos=state["itos"])


class BPETokenizer:
    """Byte-level BPE wrapper around Hugging Face ``tokenizers``."""
    kind = "bpe"

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._vocab_size = int(tokenizer.get_vocab_size())

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 16384,
        min_frequency: int = 1,
    ) -> BPETokenizer:
        if not text:
            raise ValueError("cannot train a BPE tokenizer on empty text")
        if vocab_size < 256:
            raise ValueError("BPE vocab_size must be at least 256")
        try:
            from tokenizers import Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
            from tokenizers.trainers import BpeTrainer
        except ImportError as exc:
            raise RuntimeError(
                "BPE tokenization requires the 'tokenizers' package; "
                "install it with `uv add tokenizers`"
            ) from exc

        tokenizer = Tokenizer(BPE(unk_token=None))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[],
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator([text], trainer=trainer)
        if tokenizer.get_vocab_size() < 2:
            raise RuntimeError("BPE training produced an empty vocabulary")
        return cls(tokenizer)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor(self.tokenizer.encode(text).ids, dtype=torch.long)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode([int(index) for index in ids])

    def state_dict(self) -> TokenizerState:
        return {
            "kind": self.kind,
            "json": self.tokenizer.to_str(),
            "vocab_size": self._vocab_size,
        }

    @classmethod
    def from_state(cls, state: TokenizerState) -> BPETokenizer:
        return cls.from_json(state["json"])

    @classmethod
    def from_json(cls, payload: str) -> BPETokenizer:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "BPE tokenization requires the 'tokenizers' package; "
                "install it with `uv add tokenizers`"
            ) from exc
        return cls(Tokenizer.from_str(payload))


@dataclass(frozen=True, slots=True)
class ByteTokenizer:
    """One token per UTF-8 byte, with no learned vocabulary."""

    kind: str = "byte"

    @property
    def vocab_size(self) -> int:
        return 256

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(index) for index in ids).decode("utf-8", errors="replace")

    def state_dict(self) -> TokenizerState:
        return {"kind": self.kind}

    @classmethod
    def from_state(cls, state: TokenizerState) -> ByteTokenizer:
        return cls()


Tokenizer = CharTokenizer | BPETokenizer | ByteTokenizer


def build_tokenizer(
    kind: str,
    text: str,
    vocab_size: int = 16384,
    min_frequency: int = 1,
) -> Tokenizer:
    if kind in ("char", "unicode"):
        return CharTokenizer.from_text(text)
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        return BPETokenizer.train(
            text, vocab_size=vocab_size, min_frequency=min_frequency
        )
    raise ValueError(f"unknown tokenizer: {kind}")


def tokenizer_payload(tokenizer: Tokenizer) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tokenizer_kind": tokenizer.kind,
        "tokenizer_state": tokenizer.state_dict(),
    }
    if isinstance(tokenizer, CharTokenizer):
        # Keep the historical keys for old checkpoints and external tools.
        payload["stoi"] = tokenizer.stoi
        payload["itos"] = tokenizer.itos
    return payload


def load_tokenizer(payload: dict[str, Any]) -> Tokenizer:
    state = payload.get("tokenizer_state")
    if state:
        kind = state.get("kind", payload.get("tokenizer_kind", "char"))
        if kind == "bpe":
            return BPETokenizer.from_state(state)
        if kind == "byte":
            return ByteTokenizer.from_state(state)
        return CharTokenizer.from_state(state)
    if "stoi" in payload and "itos" in payload:
        return CharTokenizer(stoi=payload["stoi"], itos=payload["itos"])
    raise ValueError("checkpoint does not contain a tokenizer")


def train_bpe_cached(
    text: str,
    vocab_size: int = 16384,
    min_frequency: int = 1,
    cache_dir: Path | None = None,
) -> BPETokenizer:
    """Train BPE once and reuse it across variants/seeds in a matrix."""
    if not text:
        raise ValueError("cannot train a BPE tokenizer on empty text")
    if cache_dir is None:
        return BPETokenizer.train(
            text, vocab_size=vocab_size, min_frequency=min_frequency
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"bpe_{vocab_size}_{min_frequency}_{digest}.json"
    if path.exists():
        return BPETokenizer.from_json(path.read_text(encoding="utf-8"))
    tokenizer = BPETokenizer.train(
        text, vocab_size=vocab_size, min_frequency=min_frequency
    )
    temporary = path.with_suffix(".tmp")
    temporary.write_text(tokenizer.tokenizer.to_str(), encoding="utf-8")
    temporary.replace(path)
    return tokenizer
