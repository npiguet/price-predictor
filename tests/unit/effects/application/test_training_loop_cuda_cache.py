"""``--keep-cuda-cache`` and the per-epoch peak GPU memory line, read
without a GPU: the CUDA calls are stubbed."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from effects.application.training_loop import TrainingLoop


@pytest.fixture
def cuda(monkeypatch):
    """Stubs for the allocator calls, recording which ran."""
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 5 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                        lambda device: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=8 * 2 ** 30))
    return calls


def _trainer(*, keep: bool):
    return SimpleNamespace(is_cuda=True, device="cuda:0",
                           config=SimpleNamespace(keep_cuda_cache=keep))


@pytest.mark.parametrize(("keep", "released"), [(False, ["empty_cache"]), (True, [])])
def test_the_cache_is_released_between_shards_unless_kept(cuda, keep, released):
    TrainingLoop._release_cache(_trainer(keep=keep))
    assert cuda == released


def test_each_epoch_logs_its_peak_and_starts_the_next_one_over(cuda, caplog):
    with caplog.at_level(logging.INFO, logger="effects.application.training_loop"):
        TrainingLoop._log_peak_memory(_trainer(keep=True), 4)
    assert ("Epoch 4 GPU memory peak: 3.00 GiB allocated, 5.00 GiB reserved, "
            "cap 7.20 GiB (cache kept between shards)") in caplog.text
    assert cuda == ["reset"]
