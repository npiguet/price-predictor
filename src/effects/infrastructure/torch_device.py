"""The device every effects command runs its model on, and the host memory
a copy to it starts from."""

from __future__ import annotations

import torch


def default_device() -> torch.device:
    """CUDA when a device is visible, else the CPU.

    ``device_count()`` as well as ``is_available()``: under
    ``CUDA_VISIBLE_DEVICES=""`` the latter can read true (the driver's raw
    count ignores the mask) while the former reads 0, and a run meant for the
    CPU would put its tensors on the GPU.
    """
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return torch.device("cuda")
    return torch.device("cpu")


def pinned(value):
    """``value`` with every tensor in it copied to page-locked host memory, so
    a ``non_blocking`` copy does not hold the host."""
    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, dict):
        return {key: pinned(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(pinned(item) for item in value)
    return value
