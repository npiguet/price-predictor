"""Gate 1's progress margins come off the card-disjoint validation pass.

They used to come from a second pass over the same sample, ``gate_one.measure``,
on the same weights. One epoch trains end to end on the fixture records, at the
default batch size so the sample spans more than one batch; the margins the
validation pass fed are then set against ``measure`` run the old way on the
weights that pass scored.
"""

from __future__ import annotations

from dataclasses import astuple, replace

import numpy as np
import pytest
import torch

from effects.application import run_context
from effects.application.gate_one import measure
from effects.application.model_loading import Runnable
from effects.application.validation_pass import FieldParts, Validator
from effects.domain.effect_predictor import EffectPredictor
from effects.infrastructure.shard_io import write_shard
from tests.unit.effects.selection_builders import control_score_of
from tests.unit.effects.training_builders import (
    LoopCorpus,
    fixture_training_config,
    make_training_loop,
)

BATCH_SIZE = 32


@pytest.fixture(scope="module")
def scored(corpus, records, tmp_path_factory):
    """One epoch's margins both ways, and its card-disjoint loss with and
    without the margins being fed."""
    assert len(records) > BATCH_SIZE
    root = tmp_path_factory.mktemp("progress")
    sample = root / "card-disjoint.jsonl.gz"
    write_shard(sample, records)
    seen: dict = {}

    class _Measured(Validator):
        """The real validator, setting each epoch's margins beside the old
        way's on the weights it scored; the control score stood in for, as
        the margins are what this measures."""

        def prepare(self, run, selection, *, rule_outputs):
            return None

        def control(self, run, fields):
            return control_score_of(0.0)

        def epoch(self, run, samples, fields):
            scores = super().epoch(run, samples, fields)
            card = scores.card
            seen["fed"] = card.progress()
            batcher = run.preparer.scoring_batcher()
            batcher.materializer = run.scoring
            seen["measured"] = measure(
                samples.card_disjoint, Runnable(run.encoder, run.predictor, batcher, fields),
                log_dispersion=run.predictor.per_entity_dispersion().detach(),
                deviance_floor=self.config.deviance_floor,
            )
            seen["loss"] = card.loss
            seen["loss without margins"] = self.score(
                samples.card_disjoint, run, fields, (FieldParts(),),
            )
            run.encoder.train()
            run.predictor.train()
            return scores

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            run_context, "EffectPredictor",
            lambda config: EffectPredictor(replace(
                config, d_model=32, n_layers=1, n_heads=2, ff_dim=64,
            )),
        )
        loop = make_training_loop(
            fixture_training_config(
                corpus, root / "out", prefetch_workers=0, epochs=1, curriculum_epoch=1,
                batch_size=BATCH_SIZE,
            ),
            LoopCorpus(
                training_shards=corpus.shards,
                validation_samples={"card-disjoint": sample, "game-disjoint": corpus.sample},
            ),
        )
        loop.validator = _Measured(loop.config, loop.device, loop.losses)
        code = loop.execute()
    assert code == 0
    return seen


def test_the_fed_margins_are_the_ones_a_second_pass_measures(scored):
    """Exactly, on the CPU: the same weights, the same records per batch."""
    np.testing.assert_array_equal(astuple(scored["fed"]), astuple(scored["measured"]))


def test_the_margins_were_measured_at_all(scored):
    """Equal NaNs would pass the test above vacuously."""
    assert not np.isnan(astuple(scored["fed"])).any()


def test_feeding_them_leaves_the_validation_loss_as_it_was(scored):
    assert scored["loss"] == scored["loss without margins"]
