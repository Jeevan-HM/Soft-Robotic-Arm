"""Select a supported training device without importing optional PyTorch early."""

from __future__ import annotations

import re
from importlib import import_module
from typing import Any


def _load_torch() -> Any:
    try:
        return import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "Training device selection requires PyTorch; use the 'train' extra "
            "and install a PyTorch build appropriate for this machine."
        ) from exc


def _mps_backend(torch: Any) -> Any:
    return getattr(getattr(torch, "backends", None), "mps", None)


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto`` to CUDA, then Metal (MPS), then CPU.

    Explicit requests never silently fall back to another device. Backend
    availability is checked here; errors from unsupported tensor operations
    later in training remain visible rather than being hidden by a fallback.
    No optional dependency or accelerator is queried for an explicit CPU.
    """

    if not isinstance(requested, str) or (
        requested not in {"auto", "cpu", "cuda", "mps"}
        and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", requested) is None
    ):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', 'cuda:N', or 'mps'")
    if requested == "cpu":
        return "cpu"

    torch = _load_torch()
    if requested == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda"
        mps = _mps_backend(torch)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable; check the GPU, driver, "
                "and CUDA-enabled PyTorch installation."
            )
        device_count = torch.cuda.device_count()
        index = 0 if requested == "cuda" else int(requested.partition(":")[2])
        if index >= device_count:
            raise RuntimeError(
                f"CUDA device {index} was requested but only {device_count} "
                "CUDA device(s) are available."
            )
        return requested

    mps = _mps_backend(torch)
    if mps is not None and mps.is_available():
        return "mps"
    if mps is None or not mps.is_built():
        raise RuntimeError("Metal (MPS) was requested but this PyTorch build has no MPS support.")
    raise RuntimeError("Metal (MPS) was requested but is unavailable on this machine or process.")
