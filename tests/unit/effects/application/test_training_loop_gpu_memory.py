"""The per-epoch peak GPU memory line, read without a GPU: the CUDA calls
are stubbed."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from effects.application.training_loop import TrainingLoop


def test_each_epoch_logs_its_peak_and_starts_the_next_one_over(monkeypatch, caplog):
    reset: list[str] = []
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 5 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: reset.append(device))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=8 * 2 ** 30))
    trainer = SimpleNamespace(is_cuda=True, device="cuda:0")
    with caplog.at_level(logging.INFO, logger="effects.application.training_loop"):
        TrainingLoop._log_peak_memory(trainer, 4)
    assert ("Epoch 4 GPU memory peak: 3.00 GiB allocated, 5.00 GiB reserved, "
            "cap 7.20 GiB") in caplog.text
    assert reset == ["cuda:0"]


def test_the_unused_memory_is_handed_back_after_each_shard_on_cuda(monkeypatch):
    released: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    TrainingLoop._release_cache(SimpleNamespace(is_cuda=True))
    TrainingLoop._release_cache(SimpleNamespace(is_cuda=False))
    assert released == [True]
