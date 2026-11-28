"""A Ctrl-C between rounds is latched on the supervisor, so the run ends and
reports it."""

from __future__ import annotations

from unittest.mock import patch

from effects.domain.collection_caps import CollectionCaps
from effects.infrastructure.collector_connector import CollectorRun, CollectorSupervisor, RoundSpec
from price_predictor.infrastructure.forge_worker_pool import ForgeWorkerPool
from price_predictor.infrastructure.worker_stops import WorkerStopSettings

_DECKS = [["Plains"]]


def _supervisor(tmp_path) -> CollectorSupervisor:
    return CollectorSupervisor(CollectorRun(
        worker_count=1, effect_records=tmp_path, run_id="run", caps=CollectionCaps(),
        stop=WorkerStopSettings(timeout=1, recycle_seconds=3600),
    ))


def _play(supervisor: CollectorSupervisor, tmp_path) -> None:
    supervisor.play_round(_DECKS, tmp_path / "decks.txt", RoundSpec(label="coverage", matches=1))


def test_a_latched_interrupt_reads_as_interrupted_and_survives_stop(tmp_path):
    supervisor = _supervisor(tmp_path)
    assert not supervisor.interrupted

    supervisor.latch_interrupt()
    supervisor.stop()

    assert supervisor.interrupted


def test_a_round_without_an_interrupt_still_runs(tmp_path):
    supervisor = _supervisor(tmp_path)

    with patch.object(ForgeWorkerPool, "run") as run:
        _play(supervisor, tmp_path)

    run.assert_called_once()
    assert supervisor.rounds == 1


def test_a_ctrl_c_in_the_supervised_block_is_latched_and_the_run_reports_it(tmp_path):
    from effects.application.collect_coverage import CollectCoverageConfig
    from effects.application.collector_common import collector_supervisor

    config = CollectCoverageConfig(effect_records=tmp_path, workers=1)
    with collector_supervisor(config) as supervisor:
        raise KeyboardInterrupt

    assert supervisor.interrupted
    assert supervisor.rounds == 0
