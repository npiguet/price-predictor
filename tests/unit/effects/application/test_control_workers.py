"""The control score prepared one stratum per process, and read narrowed to
the half's games: both prepare what the in-process, whole-stratum read does."""

from __future__ import annotations

import logging
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class _Scene:
    """The fixture run and records, and the records as two shards."""

    run: object
    records: object
    shards: tuple[Path, Path]

    def recipe(self) -> StepScoringRecipe:
        return StepScoringRecipe(self.run.preparer.settings,
                                 tuple(self.run.fields.values()), RULE_OUTPUTS)

    def prepared(self, workers: StratumWorkers | None) -> ControlScorer:
        """The control score prepared from the two shards, in process when
        ``workers`` is None."""
        readers = dict.fromkeys(STRATA, stratum_reader(self.shards))
        return ControlScorer.prepare(
            FrozenSelection(_selection(self.records), readers, workers),
            self.recipe().source(self.run.preparer), ControlFlags("hard", 0.3, 0.0),
            NO_GRIDS)

    def workers(self, cache: Path | None = None) -> StratumWorkers:
        return StratumWorkers(self.recipe(), self.run.preparer.truncations, cache=cache)


@pytest.fixture(scope="module")
def scene(run, records, shards):
    return _Scene(run, records, shards)


@pytest.fixture(scope="module")
def both(scene):
    return scene.prepared(None), scene.prepared(scene.workers())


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

    def test_a_workers_log_reaches_the_training_process(self, scene, caplog):
        with caplog.at_level(logging.INFO):
            scene.prepared(scene.workers())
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
    workers = StratumWorkers(recipe, run.preparer.truncations)
    with pytest.raises(pickle.PicklingError):
        ControlScorer.prepare(
            FrozenSelection(_selection(records), unsendable, workers),
            recipe.source(run.preparer), ControlFlags("hard", 0.3, 0.0), NO_GRIDS)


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


class TestTheKeptControlScore:
    """``--control-score-cache``: a start that matches a kept entry loads it."""

    def test_a_second_start_loads_what_the_first_kept(self, scene, tmp_path, caplog, both):
        with caplog.at_level(logging.INFO):
            scene.prepared(scene.workers(tmp_path))
            caplog.clear()
            loaded = scene.prepared(scene.workers(tmp_path))
        assert any("loaded from" in m for m in caplog.messages)
        assert not any("side by side" in m for m in caplog.messages)
        assert loaded.describe() == both[0].describe()
        assert loaded.host_bytes() == both[0].host_bytes()

    def test_a_new_preparation_version_prepares_it_again_and_drops_the_old(
            self, scene, tmp_path, caplog, monkeypatch):
        from effects.application import control_workers

        scene.prepared(scene.workers(tmp_path))
        (old,) = (p for p in tmp_path.iterdir() if p.is_dir())
        monkeypatch.setattr(control_workers, "PREPARATION_VERSION",
                            control_workers.PREPARATION_VERSION + 1)
        with caplog.at_level(logging.INFO):
            scene.prepared(scene.workers(tmp_path))
        assert any("side by side" in m for m in caplog.messages)
        (new,) = (p for p in tmp_path.iterdir() if p.is_dir())
        assert new != old

    def test_only_a_setting_preparation_reads_moves_the_key(self, run, records):
        from dataclasses import replace

        from effects.application.control_stratum import StratumPlan
        from effects.application.control_workers import _entry_key

        def key(**changed):
            settings = run.preparer.settings
            recipe = StepScoringRecipe(
                replace(settings, config=replace(settings.config, **changed)),
                tuple(run.fields.values()), RULE_OUTPUTS)
            plan = StratumPlan(recipe.source(run.preparer), (), "hard", NO_GRIDS)
            return _entry_key(recipe, _selection(records), plan)

        assert key(epochs=99, patience=1, seed=7) == key()
        assert key(keyword_expand_p=0.123) != key()

    def test_more_epochs_of_the_same_field_sets_keep_the_key(self, run, records):
        """A resume under a larger --epochs has a field set for every epoch,
        all of them sets the run already had: its kept score still loads."""
        from effects.application.control_stratum import StratumPlan
        from effects.application.control_workers import _entry_key

        def key(fields):
            recipe = StepScoringRecipe(run.preparer.settings, fields, RULE_OUTPUTS)
            plan = StratumPlan(recipe.source(run.preparer), (), "hard", NO_GRIDS)
            return _entry_key(recipe, _selection(records), plan)

        fields = tuple(run.fields.values())
        assert key(fields + (fields[-1],) * 60) == key(fields)


#: The fingerprint of the fixture's prepared control score under each
#: ``PREPARATION_VERSION``: a change to what preparation produces fails
#: :func:`test_the_preparation_version_is_bumped_with_what_it_prepares`.
PREPARED_FINGERPRINTS = {
    6: "31d1023ef0e66a418a5062c6d49696c83debd53388cf0c992008f9c5364a2a35",
}


def _tensor_fingerprint(value, digest) -> None:
    """Every tensor in ``value`` fed to ``digest``, in a fixed walk order."""
    leaf = _leaf_bytes(value)
    if leaf is not None:
        for chunk in leaf:
            digest.update(chunk)
        return
    for child in _children(value):
        _tensor_fingerprint(child, digest)


def _leaf_bytes(value) -> list[bytes] | None:
    """A tensor's shape, type and bytes, or an array's bytes; None for
    anything else."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        return [str((tuple(value.shape), value.dtype)).encode(),
                value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()]
    if isinstance(value, np.ndarray):
        return [np.ascontiguousarray(value).tobytes()]
    return None


def _field_values(value) -> list:
    """A dataclass instance's field values, in field order."""
    import dataclasses

    return [getattr(value, field.name) for field in dataclasses.fields(value)]


def _children(value) -> list:
    """What the walk visits inside ``value``, in order; nothing for a leaf
    that holds no tensor."""
    import dataclasses

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _field_values(value)
    if isinstance(value, dict):
        return [value[key] for key in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "__dict__") and not callable(value):
        return [vars(value)]
    return []


def test_the_preparation_version_is_bumped_with_what_it_prepares(both):
    """A kept control score is found by ``PREPARATION_VERSION``: a change to
    what preparation produces without a bump would load stale scores. On a
    failure, bump the version and pin the new fingerprint under it."""
    import hashlib

    from effects.application.control_workers import PREPARATION_VERSION

    digest = hashlib.sha256()
    for stratum, cache in sorted(both[0].strata.items()):
        _tensor_fingerprint([[chunk.batch, chunk.index] for chunk in cache.chunks]
                            + list(cache.steps), digest)
    assert PREPARED_FINGERPRINTS.get(PREPARATION_VERSION) == digest.hexdigest(), (
        f"the prepared tensors are {digest.hexdigest()} under PREPARATION_VERSION "
        f"{PREPARATION_VERSION}: bump it if preparation changed, and pin the new value")
