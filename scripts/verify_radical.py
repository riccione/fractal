"""Parity checks for the radical-experiment implementations.

No training is performed.  The script checks the properties that are easy to
get subtly wrong:

- LRU/GLA chunkwise training logits match token-by-token recurrent logits.
- VSA chunked decay sum matches a sequential recurrence.
- Fractal and NCA are causal: changing a future token cannot change past logits.
- Diffusion generation works across a context-window boundary.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.bags import bag_logits, bag_mce_loss, make_bag_batch
from src.diffusion import DiffusionConfig, MaskedDiffusionLM
from src.fractal import FractalConfig, FractalHierarchy
from src.lowrank import LowRankConfig, LowRankGPT
from src.mod import MoD, MoDConfig
from src.mor import MoR, MoRConfig
from src.nca import NCA, NCAConfig
from src.pipeline import GPT, Config
from src.ssm import SSM, SSMConfig
from src.tokenizer import BPETokenizer
from src.vsa import VSA, VSAConfig

torch.set_num_threads(1)


def check_ssm(arch: str) -> None:
    config = SSMConfig(
        vocab_size=20,
        block_size=32,
        n_layer=2,
        n_embd=16,
        expand=2,
        chunk_size=8,
        kind=arch,
    )
    model = SSM(config).eval()
    inputs = torch.randint(0, 20, (2, 32))
    with torch.no_grad():
        full, _ = model(inputs)
        states: list[torch.Tensor | None] = [None] * len(model.blocks)
        pieces = []
        for step in range(inputs.shape[1]):
            logits, states = model._step(inputs[:, step : step + 1], states)
            pieces.append(logits)
        recurrent = torch.cat(pieces, dim=1)
    difference = float((full - recurrent).abs().max())
    assert difference < 1e-5, f"{arch} scan mismatch: {difference}"
    print(f"PASS {arch:10s} chunkwise vs recurrent  max_abs={difference:.2e}")


def check_vsa() -> None:
    config = VSAConfig(
        vocab_size=20,
        block_size=32,
        n_scales=3,
        feature_dim=8,
        chunk_size=8,
    )
    model = VSA(config).eval()
    bound = torch.randn(2, 37, 8, dtype=torch.complex64)
    decay = model.decays[0]
    parallel = model._decayed_sum(bound, decay)
    state = torch.zeros(2, 8, dtype=torch.complex64)
    pieces = []
    for step in range(bound.shape[1]):
        state = decay * state + bound[:, step]
        pieces.append(state)
    sequential = torch.stack(pieces, dim=1)
    difference = float((parallel - sequential).abs().max())
    assert difference < 1e-5, f"vsa scan mismatch: {difference}"
    print(f"PASS vsa        chunked vs sequential  max_abs={difference:.2e}")


def check_causality(name: str, model: torch.nn.Module) -> None:
    model.eval()
    inputs = torch.randint(0, 20, (1, 32))
    changed = inputs.clone()
    changed[0, 17] = (changed[0, 17] + 1) % 20
    with torch.no_grad():
        reference = model(inputs)[0]
        perturbed = model(changed)[0]
    past = float((reference[:, :17] - perturbed[:, :17]).abs().max())
    future = float((reference[:, 17:] - perturbed[:, 17:]).abs().max())
    assert past == 0.0, f"{name} leaked future information: {past}"
    assert future > 0.0, f"{name} ignored the perturbation"
    print(f"PASS {name:10s} causal                 past=0 future={future:.2e}")


def check_diffusion() -> None:
    config = DiffusionConfig(
        vocab_size=20,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=16,
        sampling_steps=4,
    )
    model = MaskedDiffusionLM(config).eval()
    prompt = torch.randint(0, 20, (1, 5))
    output = model.generate(prompt, 40, 0.8)
    assert output.shape == (1, 45), output.shape
    assert int(output.min()) >= 0 and int(output.max()) < 20
    print(f"PASS mdlm       generation             shape={tuple(output.shape)}")


def check_bpe_tokenizer() -> None:
    text = (
        "Once upon a time there was a little girl. "
        "She found a red ball under a big tree. "
    ) * 40
    tokenizer = BPETokenizer.train(text, vocab_size=512, min_frequency=2)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids.tolist())
    assert decoded == text, "BPE decode did not round-trip"
    assert tokenizer.vocab_size >= 256
    assert ids.numel() < len(text), "BPE did not reduce the token count"
    restored = BPETokenizer.from_state(tokenizer.state_dict())
    assert restored.decode(restored.encode("Once upon a time").tolist()) == "Once upon a time"
    print(
        f"PASS bpe        round-trip            "
        f"vocab={tokenizer.vocab_size} tok/char={ids.numel() / len(text):.3f}"
    )


def check_bags() -> None:
    data = torch.arange(1000) % 20
    batch = make_bag_batch(
        data,
        batch_size=2,
        positions=8,
        bag_size=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert batch.inputs.shape == (2, 8, 4)
    assert batch.targets.shape == (2, 8, 4)
    logits = torch.randn(2, 8, 20)
    mce = bag_mce_loss(logits, batch.targets)
    dense_q = torch.zeros_like(logits)
    mass = 1.0 / batch.targets.shape[-1]
    for index in range(batch.targets.shape[-1]):
        dense_q.scatter_add_(
            2,
            batch.targets[:, :, index].unsqueeze(-1),
            torch.full_like(
                batch.targets[:, :, index].unsqueeze(-1),
                mass,
                dtype=logits.dtype,
            ),
        )
    dense = -(dense_q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    assert torch.allclose(mce, dense, atol=1e-6), (mce, dense)

    model = GPT(
        Config(
            vocab_size=20,
            block_size=8,
            n_layer=1,
            n_head=4,
            n_embd=16,
        )
    )
    output = bag_logits(model, batch.inputs)
    loss = bag_mce_loss(output, batch.targets)
    loss.backward()
    assert output.shape == (2, 8, 20)
    assert any(parameter.grad is not None for parameter in model.parameters())
    print(
        f"PASS bags       batch={tuple(batch.inputs.shape)} "
        f"mce={float(mce.detach()):.4f} loss={float(loss.detach()):.4f}"
    )


def check_mor() -> None:
    config = MoRConfig(
        vocab_size=20,
        block_size=32,
        n_layer=1,
        n_head=4,
        n_embd=16,
        n_recursions=3,
    )
    model = MoR(config)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    expected = [32, 22, 11]
    assert model.last_active_counts == expected, model.last_active_counts
    assert any(parameter.grad is not None for parameter in model.parameters())
    print(
        f"PASS mor        routing              active={model.last_active_counts} "
        f"loss={float(loss.detach()):.4f}"
    )


def check_lowrank() -> None:
    dense = GPT(
        Config(
            vocab_size=20,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=16,
        )
    )
    config = LowRankConfig(
        vocab_size=20,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=16,
        rank=4,
    )
    model = LowRankGPT(config)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    dense_params = dense.num_parameters()
    lowrank_params = model.num_parameters()
    assert lowrank_params < dense_params, (lowrank_params, dense_params)
    assert any(parameter.grad is not None for parameter in model.parameters())
    print(
        f"PASS lowrank    params               "
        f"{lowrank_params:,} < {dense_params:,} "
        f"loss={float(loss.detach()):.4f}"
    )


def check_mod() -> None:
    config = MoDConfig(
        vocab_size=20,
        block_size=32,
        n_layer=3,
        n_head=4,
        n_embd=16,
        capacity=0.5,
        first_layer_dense=True,
    )
    model = MoD(config)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    expected = [32, 16, 16]
    assert model.last_active_counts == expected, model.last_active_counts
    assert any(
        parameter.grad is not None for parameter in model.routers.parameters()
    )

    all_routed = MoD(
        MoDConfig(
            vocab_size=20,
            block_size=32,
            n_layer=3,
            n_head=4,
            n_embd=16,
            capacity=0.5,
            first_layer_dense=False,
        )
    )
    with torch.no_grad():
        all_routed(inputs)
    assert all_routed.last_active_counts == [16, 16, 16], (
        all_routed.last_active_counts
    )
    print(
        f"PASS mod        routing              active={model.last_active_counts} "
        f"all-routed={all_routed.last_active_counts} "
        f"loss={float(loss.detach()):.4f}"
    )


def main() -> int:
    torch.manual_seed(1337)
    check_bpe_tokenizer()
    check_bags()
    check_mor()
    check_lowrank()
    check_mod()
    check_ssm("lru")
    check_ssm("gla")
    check_vsa()
    check_causality(
        "fractal",
        FractalHierarchy(
            FractalConfig(
                vocab_size=20,
                block_size=32,
                n_layer=1,
                n_head=4,
                n_embd=16,
                chunk_size=8,
            )
        ),
    )
    check_causality(
        "lowrank",
        LowRankGPT(
            LowRankConfig(
                vocab_size=20,
                block_size=32,
                n_layer=2,
                n_head=4,
                n_embd=16,
                rank=4,
            )
        ),
    )
    check_causality(
        "nca",
        NCA(NCAConfig(vocab_size=20, block_size=32, n_embd=16, n_steps=3)),
    )
    check_diffusion()
    print("\nall radical parity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
