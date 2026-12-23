"""A run takes the GPU when there is one."""

from __future__ import annotations

import pytest
import torch

from run_files.torch_training import select_device


@pytest.mark.parametrize(("available", "device"), [(True, "cuda"), (False, "cpu")])
def test_the_gpu_is_taken_when_there_is_one(available, device, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert select_device() == torch.device(device)
