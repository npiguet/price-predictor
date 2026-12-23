"""Fixtures every draft unit test gets."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run on the CPU, whatever the machine has: no draft test is about the device,
    and the owner's training may be holding the GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
