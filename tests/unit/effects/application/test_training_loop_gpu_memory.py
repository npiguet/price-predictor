"""The per-epoch peak GPU memory line and the per-step peaks it is built
from, read without a GPU: the CUDA calls are stubbed."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from effects.application.step_memory import EpochMemory
from effects.application.training_loop import TrainingLoop


def test_each_epoch_logs_its_peaks_split_and_unsplit_and_the_largest_unsplit_estimate(
    monkeypatch, caplog,
):
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=8 * 2 ** 30))
    memory = EpochMemory()
    for split, estimate, allocated, reserved in (
        (False, 2.5, 3.0, 4.0), (True, 6.0, 4.5, 5.0), (False, 3.25, 2.0, 4.5),
    ):
        memory.add(split=split, estimate=estimate,
                   peaks=(int(allocated * 2 ** 30), int(reserved * 2 ** 30)))
    trainer = SimpleNamespace(is_cuda=True, device="cuda:0",
                              config=SimpleNamespace(halve_steps_over_gib=4.0))
    with caplog.at_level(logging.INFO, logger="effects.application.training_loop"):
        TrainingLoop._log_peak_memory(trainer, 4, memory)
    assert ("Epoch 4 GPU memory peak: 4.50 GiB allocated, 5.00 GiB reserved, "
            "cap 7.20 GiB; 1 step(s) halved (--halve-steps-over-gib 4.0): 3.00 GiB "
            "allocated over the whole steps, 4.50 GiB over the halved; largest "
            "whole-step estimate 3.25 GiB") in caplog.text


def test_an_epoch_with_no_split_step_says_so(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=8 * 2 ** 30))
    memory = EpochMemory()
    memory.add(split=False, estimate=1.0, peaks=(2 ** 30, 2 ** 31))
    trainer = SimpleNamespace(is_cuda=True, device="cuda:0",
                              config=SimpleNamespace(halve_steps_over_gib=4.0))
    with caplog.at_level(logging.INFO, logger="effects.application.training_loop"):
        TrainingLoop._log_peak_memory(trainer, 1, memory)
    assert ("0 step(s) halved (--halve-steps-over-gib 4.0): 1.00 GiB allocated over the "
            "whole steps, none over the halved; largest whole-step estimate 1.00 GiB"
            ) in caplog.text


def test_a_step_s_peaks_are_the_allocator_s_counters_since_its_start(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {
        "allocated_bytes.all.peak": 3, "reserved_bytes.all.peak": 5, "other": 7,
    })
    assert TrainingLoop._step_peaks(SimpleNamespace(is_cuda=True, device="cuda:0")) == (3, 5)
    assert TrainingLoop._step_peaks(SimpleNamespace(is_cuda=False, device="cpu")) is None


def test_the_unused_memory_is_handed_back_after_a_shard_near_the_cap(monkeypatch):
    """Past RELEASE_AT of the cap (7.2 GiB of 8: 5.76 GiB) and on CUDA only."""
    released: list[bool] = []
    reserved = [0]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved[0])
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=8 * 2 ** 30))
    for gib, cuda in ((5.7, True), (5.8, True), (6.5, False)):
        reserved[0] = int(gib * 2 ** 30)
        TrainingLoop._release_cache(SimpleNamespace(is_cuda=cuda, device="cuda:0"))
    assert released == [True]
