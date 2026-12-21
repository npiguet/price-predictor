"""``scripts/measure_step_memory.py`` on the fixture corpus, on CPU, with the
allocator's counters stood in for."""

from __future__ import annotations

import csv
import json

import measure_step_memory as msm
import pytest
import torch

from effects.application.step_memory import EncoderShape, StepSize
from tests.unit.effects.application.conftest import corpus  # noqa: F401
from tests.unit.effects.training_builders import fixture_run

GIB = 2 ** 30


class _Counters:
    """The CUDA allocator's counters, stood in for: each step peaks one GiB
    above the last."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.steps = 0
        self.shards = 0

    def cap(self) -> float:
        return 7.2 * GIB

    def start_step(self) -> int:
        self.steps += 1
        return GIB // 2

    def peaks(self) -> tuple[int, int]:
        return self.steps * GIB, (self.steps + 1) * GIB

    def after_shard(self) -> None:
        self.shards += 1

    def after_out_of_memory(self) -> None:
        self.released = True


@pytest.fixture(scope="module")
def measured(corpus, records, tmp_path_factory):  # noqa: F811
    run = fixture_run(corpus, records, tmp_path_factory.mktemp("measure"))
    return msm.ready_to_measure(run, torch.device("cpu"))


def _weights(measured):
    return {name: value.detach().clone()
            for name, value in measured.run.predictor.state_dict().items()}


def _assert_estimates_match_drivers(rows, measured):
    encoder = EncoderShape.of(measured.run.spec.config)
    for row in rows:
        terms = {name: row[name] for name in StepSize.__dataclass_fields__}
        assert row["encoder_positions"] > 0
        assert row["slots"] > 0
        assert row["estimate_gib"] == pytest.approx(StepSize(**terms).estimate(encoder))


def test_each_step_is_measured_and_trains_nothing(measured, corpus):  # noqa: F811
    before = _weights(measured)
    counters = _Counters()
    rows = msm.measure_steps(measured, msm.ShardPlan(corpus.shards[:2], steps_per_shard=3,
                                                     warmup=2), counters)
    assert [row["step"] for row in rows] == list(range(6))
    assert [row["warmup"] for row in rows] == [True, True, False, False, False, False]
    assert [row["shard"] for row in rows] == [corpus.shards[0].name] * 3 + [
        corpus.shards[1].name] * 3
    assert counters.shards == 2
    assert [row["peak_allocated_gib"] for row in rows] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [row["before_gib"] for row in rows] == [0.5] * 6
    _assert_estimates_match_drivers(rows, measured)
    after = _weights(measured)
    assert list(after) == list(before)
    assert [name for name in before if not torch.equal(after[name], before[name])] == []


def _rows(estimates, peaks, warmup=0):
    return [
        {"step": i, "warmup": i < warmup, "estimate_gib": e, "peak_allocated_gib": p,
         "peak_reserved_gib": p + 0.5, "encoder_positions": int(e * 1000), "slots": i + 1,
         "slot_pairs": (i + 1) ** 2, "entities": 3 * i + 1, "relations": 2 * i,
         "out_of_memory": False}
        for i, (e, p) in enumerate(zip(estimates, peaks))
    ]


def test_the_threshold_keeps_the_shifted_line_at_the_target_share_of_the_cap():
    # Peak = 1 + 2 x estimate, but one step 0.3 GiB above the line; the first,
    # a warm-up step, far off it and left out of the fit.
    estimates = [9.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    peaks = [20.0, 2.0, 3.0, 4.3, 5.0, 6.0]
    summary = msm.with_split_share(
        msm.fit(_rows(estimates, peaks, warmup=1), cap_gib=8.0, target_share=0.85),
        _rows(estimates, peaks, warmup=1))
    line = summary["line"]
    assert summary["steps"] == 5
    assert line["slope"] == pytest.approx(2.0, abs=0.1)
    margin = line["largest_residual_gib"]
    assert margin > 0
    expected = (0.85 * 8.0 - line["intercept_gib"] - margin) / line["slope"]
    assert summary["halve_steps_over_gib"] == pytest.approx(expected)
    assert summary["halve_steps_over_gib"] < summary["halve_steps_over_gib_line_only"]
    assert summary["largest_peak_allocated_gib"] == 6.0
    assert summary["split_share"] == pytest.approx(
        sum(e > summary["halve_steps_over_gib"] for e in estimates[1:]) / 5)


def test_the_outputs_are_one_row_per_step_and_the_summary(tmp_path):
    rows = _rows([0.5, 1.0, 1.5], [2.0, 3.0, 4.0])
    msm.write_outputs(tmp_path, rows, {"halve_steps_over_gib": 1.25})
    with (tmp_path / msm.CSV_NAME).open(encoding="utf-8") as file:
        read = list(csv.DictReader(file))
    assert [row["step"] for row in read] == ["0", "1", "2"]
    assert json.loads((tmp_path / msm.JSON_NAME).read_text(encoding="utf-8")) == {
        "halve_steps_over_gib": 1.25}


def test_a_step_out_of_memory_is_recorded_and_passed_over(measured, corpus, monkeypatch):  # noqa: F811
    train = msm._train

    def fails_second(measured_run, ready, step):
        if step == 1:
            raise torch.OutOfMemoryError("stubbed")
        train(measured_run, ready, step)

    monkeypatch.setattr(msm, "_train", fails_second)
    counters = _Counters()
    rows = msm.measure_steps(measured, msm.ShardPlan(corpus.shards[:1], steps_per_shard=3,
                                                     warmup=0), counters)
    assert [row["out_of_memory"] for row in rows] == [False, True, False]
    assert counters.released


def test_the_fit_leaves_out_the_steps_out_of_memory():
    rows = _rows([0.5, 1.0, 1.5, 2.0, 9.0], [2.0, 3.0, 4.0, 5.0, 7.1])
    rows[-1]["out_of_memory"] = True
    summary = msm.fit(rows, cap_gib=8.0, target_share=0.85)
    assert summary["steps"] == 4
    assert summary["line"]["slope"] == pytest.approx(2.0)
    assert summary["out_of_memory_steps"] == 1
    assert summary["smallest_out_of_memory_estimate_gib"] == 9.0
