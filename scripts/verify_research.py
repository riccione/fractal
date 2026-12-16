"""Tensor-level checks for the cheaper-and-smarter research modules.

No training experiments are run here; this script verifies the n-gram prior
table, Muon updates, local-feature causality, and value-residual modes.
"""

from __future__ import annotations

import math

import torch

from src.compress import InterpolatedNGram
from src.local_gpt import LocalConfig, LocalGPT
from src.local_ssm import LocalSSM, LocalSSMConfig
from src.nca import NCA, NCAConfig
from src.optim import build_muon_optimizers, split_muon_parameters
from src.pipeline import GPT, Config, build_model
from src.prior import NgramPrior
from src.value_residual import ValueResidualConfig, ValueResidualGPT

torch.set_num_threads(1)


def check_prior() -> None:
    data = [((index * 7 + index // 3) % 5) for index in range(300)]
    prior = NgramPrior(order=3, discount=0.75, alpha=0.1, vocab_size=5)
    prior.fit(data)
    table = prior.log_prob_table(data)
    target = torch.tensor(data, dtype=torch.long)
    positions = torch.arange(1, len(data))
    prior_bpc = float(-table[positions, target[1:]].mean().item() / math.log(2))
    reference = InterpolatedNGram(
        order=3, discount=0.75, alpha=0.1, vocab_size=5
    )
    reference.fit(data)
    reference_bpc = reference.bits_per_token(data)
    assert abs(prior_bpc - reference_bpc) < 1e-5, (prior_bpc, reference_bpc)
    row_sums = table.exp().sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    print(
        f"PASS prior      table bpc={prior_bpc:.4f} "
        f"reference={reference_bpc:.4f}"
    )


def check_muon() -> None:
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=20, block_size=16, n_layer=2, n_head=4, n_embd=16))
    muon_params, other_params = split_muon_parameters(model)
    assert muon_params and other_params
    assert all(parameter.ndim == 2 for parameter in muon_params)
    inputs = torch.randint(0, 20, (2, 16))
    targets = torch.randint(0, 20, (2, 16))
    optimizers = build_muon_optimizers(
        model, lr=0.01, adam_lr=1e-3, nesterov=True
    )
    before = muon_params[0].detach().clone()
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    _, loss = model(inputs, targets)
    assert loss is not None
    loss.backward()
    for optimizer in optimizers:
        optimizer.step()
    assert torch.isfinite(loss)
    assert torch.isfinite(muon_params[0]).all()
    assert not torch.equal(before, muon_params[0])
    assert torch.equal(model.wte.weight, model.lm_head.weight)
    local = LocalGPT(
        LocalConfig(
            vocab_size=20,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=16,
            local_mode="bigram",
            history=3,
            use_attention=False,
        )
    )
    embedding_ids = {
        id(parameter)
        for module in local.modules()
        if isinstance(module, torch.nn.Embedding)
        for parameter in module.parameters()
    }
    local_muon, _ = split_muon_parameters(local)
    assert local_muon
    assert not embedding_ids.intersection(id(parameter) for parameter in local_muon)
    print(
        f"PASS muon       muon_params={len(muon_params)} "
        f"adamw_params={len(other_params)} loss={float(loss.detach()):.4f}"
    )


def check_causality(name: str, model: torch.nn.Module) -> None:
    model.eval()
    inputs = torch.randint(0, 20, (1, 32))
    changed = inputs.clone()
    changed[0, 17] = (changed[0, 17] + 1) % 20
    with torch.no_grad():
        reference = model(inputs)[0]
        perturbed = model(changed)[0]
    past = float((reference[:, :17] - perturbed[:, :17]).abs().max())
    future = float((reference[:, :17 + 1 :] - perturbed[:, :17 + 1 :]).abs().max())
    assert past == 0.0, f"{name} leaked future information: {past}"
    assert future > 0.0, f"{name} ignored the perturbation"
    print(f"PASS {name:10s} causal                 past=0 future={future:.2e}")


def check_local() -> None:
    torch.manual_seed(0)
    config = LocalConfig(
        vocab_size=20,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=16,
        local_mode="both",
        conv_kernel=3,
        bigram_bias=True,
        history=3,
    )
    model = LocalGPT(config)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert model.prev_embeds is not None
    check_causality("local", model)
    restored = build_model("local", {
        "vocab_size": 20,
        "block_size": 32,
        "n_layer": 2,
        "n_head": 4,
        "n_embd": 16,
        "local_mode": "bigram",
        "history": 3,
    })
    assert restored.num_parameters() > 0
    noattn = LocalGPT(
        LocalConfig(
            vocab_size=20,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=16,
            local_mode="both",
            conv_kernel=3,
            history=3,
            use_attention=False,
        )
    )
    noattn_logits, noattn_loss = noattn(inputs, targets)
    assert noattn_logits.shape == (2, 32, 20)
    assert noattn_loss is not None
    noattn_loss.backward()
    assert not any(hasattr(block, "attn") for block in noattn.blocks)
    check_causality("local-noa", noattn)
    print(
        f"PASS local      history={config.history} "
        f"params={model.num_parameters():,} loss={float(loss.detach()):.4f}"
    )


def check_non_transformers() -> None:
    torch.manual_seed(0)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    for kind in ("lru", "gla"):
        model = LocalSSM(
            LocalSSMConfig(
                vocab_size=20,
                block_size=32,
                n_layer=2,
                n_embd=16,
                expand=2,
                chunk_size=8,
                kind=kind,
                history=3,
            )
        )
        logits, loss = model(inputs, targets)
        assert logits.shape == (2, 32, 20)
        assert loss is not None
        loss.backward()
        check_causality(f"local-{kind}", model)
        print(
            f"PASS local-{kind:3s}  params={model.num_parameters():,} "
            f"loss={float(loss.detach()):.4f}"
        )
    nca = NCA(
        NCAConfig(
            vocab_size=20,
            block_size=32,
            n_embd=16,
            n_steps=3,
            kernel_size=3,
            history=3,
        )
    )
    logits, loss = nca(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    check_causality("nca-hist", nca)
    restored = build_model(
        "local-ssm",
        {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_embd": 16,
            "expand": 2,
            "chunk_size": 8,
            "kind": "gla",
            "history": 2,
        },
    )
    assert restored.num_parameters() > 0
    print(
        f"PASS nca-hist   params={nca.num_parameters():,} "
        f"loss={float(loss.detach()):.4f}"
    )


def check_value_residual() -> None:
    torch.manual_seed(0)
    inputs = torch.randint(0, 20, (2, 32))
    targets = torch.randint(0, 20, (2, 32))
    residual = ValueResidualGPT(
        ValueResidualConfig(
            vocab_size=20,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=16,
            mode="residual",
        )
    )
    shared = ValueResidualGPT(
        ValueResidualConfig(
            vocab_size=20,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=16,
            mode="shared",
        )
    )
    logits, loss = residual(inputs, targets)
    assert logits.shape == (2, 32, 20)
    assert loss is not None
    loss.backward()
    assert shared.num_parameters() < residual.num_parameters()
    with torch.no_grad():
        shared_logits, _ = shared(inputs)
    assert shared_logits.shape == (2, 32, 20)
    check_causality("value-res", residual)
    assert build_model(
        "value-residual",
        {
            "vocab_size": 20,
            "block_size": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 16,
            "mode": "residual",
        },
    ).num_parameters() == residual.num_parameters()
    print(
        f"PASS value-res  residual={residual.num_parameters():,} "
        f"shared={shared.num_parameters():,} loss={float(loss.detach()):.4f}"
    )


def main() -> int:
    check_prior()
    check_muon()
    check_local()
    check_non_transformers()
    check_value_residual()
    print("\nall research checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
