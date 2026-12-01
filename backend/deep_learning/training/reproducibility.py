"""Shared reproducibility controls for TFT training processes."""

from __future__ import annotations


def lightning_deterministic_mode() -> bool | str:
    """Return strict True on CPU and 'warn' on CUDA where some ops lack deterministic backward kernels."""
    import torch

    return "warn" if torch.cuda.is_available() else True


def configure_tft_reproducibility() -> None:
    """Use deterministic execution controls for TFT training on CPU and CUDA."""
    import os
    import torch

    cuda_available = bool(torch.cuda.is_available())
    cpu_threads = max(1, min(4, os.cpu_count() or 2)) if cuda_available else 1
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # The process may already have initialized the inter-op pool.  The
        # intra-op setting above still bounds execution variance.
        pass
    torch.use_deterministic_algorithms(True, warn_only=cuda_available)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
