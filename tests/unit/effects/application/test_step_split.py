"""A training step too large for the card, run as two pieces (``--halve-steps-over-gib``).

The step is drawn whole and cut after: the pieces carry the whole step's
draws, and their losses and gradients, each piece scaled by its share, sum to
the whole step's. A run that splits some of its steps trains the same records
in the same number of steps, and a resume may change the threshold.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from effects.application.device_step import DeviceStep, SplitStep, pieces_of
from effects.application.step_loss import LossRequest, StepLossComputer, summed_losses
from effects.application.step_memory import (
    LAYER_BYTES_PER_DIMENSION,
    EncoderShape,
    EpochMemory,
    StepSize,
)
from effects.application.step_preparation import ShardTask, StepReady, step_rng
from effects.domain.aux_heads import Head
from effects.infrastructure.effect_model_store import load_resume_state
from tests.unit.effects.application.training_run_support import SEED, RunPlan
from tests.unit.effects.training_builders import fixture_run

pytestmark = pytest.mark.usefixtures("single_thread")

#: Records per step, as the fixture run's batch.
BATCH = 8


@pytest.fixture(scope="module")
def run(corpus, records, tmp_path_factory):
    return fixture_run(corpus, records, tmp_path_factory.mktemp("split"), lethality_copies=2)


@pytest.fixture(scope="module")
def trainable(run, records):
    """The fixture records no validation stratum holds, which a training
    shard may."""
    excluded = run.preparer.split.validation_games
    return [record for record in records if record.game_id not in excluded]


def _fields(run):
    return run.fields[max(run.fields)]


def _prepared(run, records, index: int, halve_steps_over_gib: float | None):
    return run.preparer.prepare_training_step(
        records, fields=_fields(run), rng=step_rng(SEED, 1, 1, index),
        halve_steps_over_gib=halve_steps_over_gib,
    )


def _gradients(run) -> dict[str, torch.Tensor]:
    grads = {
        f"{owner}.{name}": param.grad.clone()
        for owner, module in (("encoder", run.encoder), ("predictor", run.predictor))
        for name, param in module.named_parameters() if param.grad is not None
    }
    run.encoder.zero_grad(set_to_none=True)
    run.predictor.zero_grad(set_to_none=True)
    return grads


def _losses(run, pieces):
    """Each piece's loss with its backward, as the trainer takes them; the
    modules in evaluation mode, so no dropout draw tells two passes apart,
    and the scoring device half, which puts no noise on ``e``."""
    computer = StepLossComputer(run.spec.config, torch.device("cpu"))
    run.encoder.eval()
    run.predictor.eval()
    try:
        losses = []
        for piece in pieces:
            computed = computer.device_loss(
                piece.step, run, run.scoring,
                LossRequest(report_parts=True, share=piece.share),
            )
            computed.total.backward()
            losses.append(computed)
        return summed_losses(losses), _gradients(run)
    finally:
        run.encoder.train()
        run.predictor.train()


@pytest.mark.parametrize("index", range(3))
def test_a_split_step_s_loss_and_every_gradient_equal_the_whole_step_s(run, trainable, index):
    records = trainable[BATCH * index:BATCH * (index + 1)]
    whole = _prepared(run, records, index, None)
    split = _prepared(run, records, index, 0.0)
    assert isinstance(whole.prepared, DeviceStep) and isinstance(split.prepared, SplitStep)
    first, second = split.prepared.pieces
    assert first.share.records + second.share.records == pytest.approx(1.0)
    assert first.share.texts + second.share.texts == pytest.approx(1.0)
    assert first.share.value_lines + second.share.value_lines == pytest.approx(1.0)
    # The halves share texts, which the second encodes and does not score.
    texts = len(whole.prepared.batch.staged.rows)
    assert len(second.step.batch.staged.rows) > round(second.share.texts * texts)
    assert Head.MLM in first.step.heads

    expected, expected_grads = _losses(run, pieces_of(whole.prepared))
    got, grads = _losses(run, split.prepared.pieces)
    torch.testing.assert_close(got.total, expected.total, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got.shipped, expected.shipped, rtol=1e-5, atol=1e-6)
    assert got.terms.keys() == expected.terms.keys()
    for head, term in expected.terms.items():
        torch.testing.assert_close(got.terms[head], term, rtol=1e-5, atol=1e-6, msg=head)
    got_parts, expected_parts = got.parts.as_dict(), expected.parts.as_dict()
    assert got_parts.keys() == expected_parts.keys()
    for name, value in expected_parts.items():
        assert got_parts[name] == pytest.approx(value, rel=1e-5, abs=1e-6), name
    assert grads.keys() == expected_grads.keys()
    for name, grad in expected_grads.items():
        torch.testing.assert_close(
            grads[name], grad, rtol=1e-4, atol=1e-6 * max(1.0, grad.abs().max().item()),
            msg=name,
        )


def test_the_draws_do_not_depend_on_the_threshold(run, trainable):
    """Each split step reads the whole step's draws: its texts as the whole
    step encoded them (keyword expansion), its slots reading the same texts
    (context dropout), and the MLM pass masking the same tokens."""
    task = ShardTask(shard=Path("fixture"), epoch=1, position=1, budget=4, fields=_fields(run))
    whole = [m for m in run.preparer.shard_steps(task, trainable) if isinstance(m, StepReady)]
    split = [m for m in run.preparer.shard_steps(replace(task, halve_steps_over_gib=0.0), trainable)
             if isinstance(m, StepReady)]
    assert len(whole) == len(split) == task.budget
    for one, cut in zip(whole, split):
        assert (one.estimate, one.buckets, one.families) == (cut.estimate, cut.buckets,
                                                             cut.families)
        assert one.estimate == StepSize.of(one.prepared).estimate(
            EncoderShape.of(run.preparer.config))
        staged = one.prepared.batch.staged
        masked = []
        for piece in cut.prepared.pieces:
            _assert_reads_the_whole_step_s_encodings(piece.step, staged)
            if Head.MLM in piece.step.heads:
                masked += piece.step.heads[Head.MLM].targets.tolist()
        assert Counter(masked) == Counter(one.prepared.heads[Head.MLM].targets.tolist())


def _assert_reads_the_whole_step_s_encodings(piece: DeviceStep, staged) -> None:
    own = piece.batch.staged
    for text, row in own.rows.items():
        whole_row = staged.rows[text]
        length = int(staged.encoder_inputs["attention_mask"][whole_row].sum())
        assert int(own.encoder_inputs["attention_mask"][row].sum()) == length
        for key, value in staged.encoder_inputs.items():
            assert torch.equal(own.encoder_inputs[key][row, :length],
                               value[whole_row, :length]), key
    e_rows = piece.batch.inputs.e_rows
    assert set(e_rows[e_rows >= 0].tolist()) <= set(range(len(own.rows)))


def test_the_estimate_reads_the_run_s_encoder_shape(run, trainable, monkeypatch):
    """An encoder twice as deep keeps twice the activations per position, so
    the step's estimate grows by its encoder term, the default shape's
    estimate passing whole a step the deeper encoder cannot hold."""
    records = trainable[:BATCH]
    shallow = _prepared(run, records, 0, None)
    config = run.preparer.config
    monkeypatch.setattr(run.preparer, "config",
                        replace(config, encoder_layers=2 * config.encoder_layers))
    deep = _prepared(run, records, 0, None)
    positions = StepSize.of(shallow.prepared).encoder_positions
    added = positions * LAYER_BYTES_PER_DIMENSION * config.encoder_d_model * config.encoder_layers
    assert deep.estimate - shallow.estimate == pytest.approx(added / 2 ** 30)


def test_one_record_is_never_split(run, trainable):
    step = _prepared(run, trainable[:1], 0, 0.0)
    assert isinstance(step.prepared, DeviceStep)


def test_a_step_is_split_only_above_the_threshold(run, trainable):
    records = trainable[:BATCH]
    estimate = _prepared(run, records, 0, None).estimate
    assert isinstance(_prepared(run, records, 0, estimate).prepared, DeviceStep)
    assert isinstance(_prepared(run, records, 0, estimate * 0.99).prepared, SplitStep)


def _recording_estimates(monkeypatch, sink: list[tuple[bool, float]]) -> None:
    real = EpochMemory.add

    def add(self, *, split, estimate, peaks):
        sink.append((split, estimate))
        real(self, split=split, estimate=estimate, peaks=peaks)

    monkeypatch.setattr(EpochMemory, "add", add)


def _drawn_shares(outcome: dict) -> list[list[str]]:
    """Each epoch's trained records by rarity bucket and by effect family,
    without the heads' losses the line also carries."""
    return [[line for line in message.splitlines() if not line.lstrip().startswith("heads:")]
            for message in outcome["shares"]]


def test_a_run_splitting_some_steps_trains_the_same_steps(runner, tmp_path):
    """The same records in the same number of steps, whichever were split."""
    unsplit: list[tuple[bool, float]] = []
    _recording_estimates(runner.monkeypatch, unsplit)
    plain = runner.run(tmp_path / "plain", RunPlan(workers=0))
    threshold = sorted(estimate for _split, estimate in unsplit)[len(unsplit) // 2]

    steps: list[tuple[bool, float]] = []
    _recording_estimates(runner.monkeypatch, steps)
    cut = runner.run(
        tmp_path / "cut", RunPlan(workers=0, config={"halve_steps_over_gib": threshold}),
    )

    assert not any(split for split, _estimate in unsplit)
    assert [estimate for _split, estimate in steps] == [e for _split, e in unsplit]
    assert 0 < sum(split for split, _estimate in steps) < len(steps)
    assert all(split == (estimate > threshold) for split, estimate in steps)
    assert _drawn_shares(cut) == _drawn_shares(plain)
    assert (load_resume_state(tmp_path / "cut")["step"]
            == load_resume_state(tmp_path / "plain")["step"])


def test_a_resume_may_change_the_threshold_silently(runner, tmp_path, caplog):
    out = tmp_path / "interrupted"
    runner.run(out, RunPlan(workers=0, interrupt_after=1))
    saved = load_resume_state(out)["step"]
    with caplog.at_level(logging.WARNING, logger="effects.application.resume_state"):
        resumed = runner.run(
            out, RunPlan(workers=0, resume=True, config={"halve_steps_over_gib": 0.0}),
        )
    assert resumed["losses"]
    assert "halve_steps_over_gib" not in caplog.text
    assert load_resume_state(out)["step"] == 2 * saved
