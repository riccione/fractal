"""Runtime helpers for automatic CPU/GPU device selection."""

from __future__ import annotations

import os

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve an explicit device or pick the best available one."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "Install a CUDA torch wheel and verify the NVIDIA driver."
        )
    if device.type == "mps" and (
        not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available.")
    if device.type not in ("cpu", "cuda", "mps"):
        raise RuntimeError(f"unsupported device: {device}")
    return device


def resolve_arch_device(device: torch.device, arch: str) -> torch.device:
    """Fall back to CPU for FSM-R on MPS, where complex tensors are unsupported."""
    if device.type == "mps" and arch == "fsm-r":
        print(
            "warning: fsm-r uses complex tensors, which are not supported on "
            "MPS; falling back to CPU",
            flush=True,
        )
        return torch.device("cpu")
    return device


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"
    if device.type == "mps":
        return "mps (Apple GPU)"
    return "cpu"


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def cpu_thread_count(threads: int) -> int:
    if threads > 0:
        return threads
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def configure_runtime(seed: int, threads: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        capability = torch.cuda.get_device_capability(device)
        if capability[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
    ):
        torch.mps.manual_seed(seed)

    torch.set_num_threads(cpu_thread_count(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op threads can only be set before parallel work starts.
        pass
