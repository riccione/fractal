"""Optimizer experiments for faster and cheaper training.

Muon applies a Newton-Schulz orthogonalization to the momentum buffer of 2D
hidden weight matrices.  Embeddings, the output head, and 1D parameters stay on
AdamW.  This is a small, self-contained implementation for the repo's CPU
experiments; it is not a distributed production optimizer.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the orthogonal factor of a 2D matrix with quintic iterations."""
    if grad.ndim != 2:
        raise ValueError("Newton-Schulz orthogonalization expects a 2D matrix")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad
    transposed = False
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x


class Muon(torch.optim.Optimizer):
    """SGD with momentum and Newton-Schulz orthogonalization for 2D weights."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        ns_steps: int = 5,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.ndim != 2:
                    raise ValueError("Muon only supports 2D parameters")
                grad = parameter.grad
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1.0 - beta)
                update = grad.lerp(buffer, beta) if nesterov else buffer
                update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                update = update * (max(1.0, parameter.size(0) / parameter.size(1)) ** 0.5)
                if weight_decay != 0.0:
                    parameter.mul_(1.0 - lr * weight_decay)
                parameter.add_(update, alpha=-lr)
        return loss


def split_muon_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable params into Muon-eligible 2D weights and the rest.

    Embedding tables (including tied output heads) stay on AdamW; applying
    orthogonalized momentum to embedding rows is not standard Muon.
    """
    embedding_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
        for parameter in module.parameters()
    }
    muon: list[nn.Parameter] = []
    other: list[nn.Parameter] = []
    for _name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            parameter.ndim == 2
            and id(parameter) not in embedding_ids
        ):
            muon.append(parameter)
        else:
            other.append(parameter)
    return muon, other


def build_muon_optimizers(
    model: nn.Module,
    lr: float = 0.02,
    adam_lr: float = 3e-4,
    momentum: float = 0.95,
    weight_decay: float = 0.01,
    nesterov: bool = False,
    betas: tuple[float, float] = (0.9, 0.95),
    ns_steps: int = 5,
) -> list[torch.optim.Optimizer]:
    """Build Muon for hidden matrices and AdamW for embeddings/head/1D params."""
    muon_params, other_params = split_muon_parameters(model)
    optimizers: list[torch.optim.Optimizer] = []
    if muon_params:
        optimizers.append(
            Muon(
                muon_params,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=nesterov,
                ns_steps=ns_steps,
            )
        )
    if other_params:
        decay = [parameter for parameter in other_params if parameter.ndim >= 2]
        no_decay = [parameter for parameter in other_params if parameter.ndim < 2]
        groups: list[dict[str, Any]] = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        optimizers.append(
            torch.optim.AdamW(
                groups,
                lr=adam_lr,
                betas=betas,
            )
        )
    return optimizers
