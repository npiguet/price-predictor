"""The control score prepared one stratum per process, and read narrowed to
the half's games: both prepare what the in-process, whole-stratum read does."""

from __future__ import annotations

import logging
import math
import pickle

import pytest

from effects.application.control_items import ControlScoreError
from effects.application.control_score import ControlFlags, ControlScorer, FrozenSelection
from effects.application.control_stratum import HalfScope
from effects.application.control_workers import StepScoringRecipe, StratumWorkers
from effects.application.freeze_selection_set import stratum_reader
from effects.application.stratum_records import selection_records
from effects.domain.probe_readouts import READOUTS
from effects.domain.selection_set import DEVIANCE, PROBES, RULE_TESTS
from effects.infrastructure.shard_io import read_shard, write_shard
from tests.unit.effects.application.test_control_score import (
    RULE_OUTPUTS,
    STRATA,
    _epoch,
    _selection,
)
from tests.unit.effects.training_builders import fixture_run


@pytest.fixture(scope="module")
def run(corpus, records, tmp_path_factory):
    return fixture_run(corpus, records, tmp_path_factory.mktemp("control-workers"))


@pytest.fixture(scope="module")
def shards(records, tmp_path_factory):
    """The fixture records as two shards, every record twice, so copies count."""
    directory = tmp_path_factory.mktemp("stratum")
    records = list(records)
    half = len(records) // 2
    paths = (directory / "shard-00001.jsonl.gz", directory / "shard-00002.jsonl.gz")
    write_shard(paths[0], records[:half] + records[:half])
    write_shard(paths[1], records[half:] + records[half:])
    return paths


#: The fixture's grids fit the test editor of ``test_control_score`` alone,
#: and a worker builds the real one.
NO_GRIDS = HalfScope(components=(PROBES, RULE_TESTS, DEVIANCE))


def _prepared(run, records, shards, *, workers: bool):
    selection = _selection(records)
    recipe = StepScoringRecipe(run.preparer.settings, tuple(run.fields.values()),
                               RULE_OUTPUTS)
    return ControlScorer.prepare(
        FrozenSelection(selection, dict.fromkeys(STRATA, stratum_reader(shards))),
        recipe.source(run.preparer), ControlFlags("hard", 0.3, 0.0), NO_GRIDS,
        workers=StratumWorkers(recipe, run.preparer.truncations) if workers else None)


@pytest.fixture(scope="module")
def both(run, records, shards):
    return (_prepared(run, records, shards, workers=False),
            _prepared(run, records, shards, workers=True))


class TestStratumWorkers:
    def test_they_prepare_what_the_training_process_prepares(self, both):
        in_process, in_workers = both
        assert in_workers.describe() == in_process.describe()
        assert in_workers.host_bytes() == in_process.host_bytes()

    def test_the_two_caches_score_alike(self, run, both):
        """Alike to the last bits a deviance item's set order may move
        (``docs/evaluation.md``)."""
        in_process, in_workers = (_epoch(run, scorer) for scorer in both)
        for stratum in STRATA:
            expected = in_process.strata[stratum].components
            got = in_workers.strata[stratum].components
            assert set(got) == set(expected) == {PROBES, RULE_TESTS, DEVIANCE}
            for component, value in expected.items():
                assert math.isfinite(value)
                assert math.isclose(got[component], value, rel_tol=1e-9), component

    def test_a_workers_log_reaches_the_training_process(self, run, records, shards,
                                                         caplog):
        with caplog.at_level(logging.INFO):
            _prepared(run, records, shards, workers=True)
        for stratum in STRATA:
            assert any(f"Control score, {stratum} selection: reading 2 shard(s)" in m
                       for m in caplog.messages)
            assert any(f"Control score, {stratum} selection:" in m and "prepared in" in m
                       for m in caplog.messages)


def test_a_control_score_refusal_survives_pickling():
    error = pickle.loads(pickle.dumps(ControlScoreError("card-disjoint", "selection",
                                                        "grids", "no item")))
    assert (error.stratum, error.component, str(error)) == (
        "card-disjoint", "grids", "card-disjoint selection, grids: no item")


class TestTheNarrowedRead:
    def test_it_yields_what_the_whole_stratum_read_yields(self, records, shards):
        """Each kept record with the copy number the whole read gives it."""
        games = frozenset(sorted({r.game_id for r in records})[::2])
        wanted = frozenset(r.record_id for r in records)
        copies = frozenset((r.record_id, 1) for r in records)

        def everything():
            return [list(read_shard(path)) for path in shards]

        def summary(read):
            return [(record.record_id, distinct, copy) for record, distinct, copy
                    in selection_records(read, games=games, records=wanted, copies=copies)]

        whole = summary(everything)
        assert whole and summary(stratum_reader(shards)) == whole

    def test_it_skips_the_other_games(self, records, shards):
        games = frozenset(sorted({r.game_id for r in records})[:1])
        narrowed = stratum_reader(shards).of_games(games)
        read = [record.game_id for shard in narrowed() for record in shard]
        assert read and set(read) == games


def test_a_stratum_that_cannot_be_sent_raises_its_own_error(run, records):
    """A worker that never starts leaves nothing to join, and the pickling
    error is what reaches the run."""
    recipe = StepScoringRecipe(run.preparer.settings, tuple(run.fields.values()),
                               RULE_OUTPUTS)
    unsendable = dict.fromkeys(STRATA, lambda: [list(records)])
    with pytest.raises(pickle.PicklingError):
        ControlScorer.prepare(
            FrozenSelection(_selection(records), unsendable), recipe.source(run.preparer),
            ControlFlags("hard", 0.3, 0.0), NO_GRIDS,
            workers=StratumWorkers(recipe, run.preparer.truncations))


@pytest.mark.parametrize("name", sorted(READOUTS))
def test_every_probe_readout_pickles_and_reads_alike(name):
    """A control score's cache holds a readout per probe item, and a worker
    sends its cache pickled."""
    import torch

    from effects.domain.output_layout import PER_ENTITY_WIDTH, VERDICT_LAYOUT

    readout = READOUTS[name]
    generator = torch.Generator().manual_seed(0)
    outputs = torch.randn(2, 3, PER_ENTITY_WIDTH, generator=generator)
    verdict = torch.randn(2, VERDICT_LAYOUT.width, generator=generator)
    again = pickle.loads(pickle.dumps(readout))
    assert torch.equal(torch.as_tensor(again(outputs, verdict, 1, 2)),
                       torch.as_tensor(readout(outputs, verdict, 1, 2)))
