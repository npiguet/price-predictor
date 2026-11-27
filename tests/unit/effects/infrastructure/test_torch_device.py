"""The device every effects command runs its model on."""

import torch

from effects.infrastructure.torch_device import default_device


def test_a_cuda_build_that_sees_no_device_runs_on_the_cpu(monkeypatch):
    # What CUDA_VISIBLE_DEVICES="" gives on this box: available, no device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert default_device() == torch.device("cpu")


def test_a_visible_device_is_used(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert default_device() == torch.device("cuda")


def test_no_cuda_runs_on_the_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert default_device() == torch.device("cpu")
