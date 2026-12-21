"""The ``-D`` system properties a MatchWorkerMain worker reads its launch from,
in the order its command line passes them (a collection cap that names a
property set later is replaced by it)."""

from __future__ import annotations

from price_predictor.infrastructure.worker_stops import (
    RECYCLE_SECONDS_PROPERTY,
    STOP_FILE_PROPERTY,
)
from sealed.infrastructure.forge_workers._launch import (
    WorkerDecks,
    WorkerLaunch,
    WorkerRecords,
    WorkerStopProtocol,
)


def system_properties(launch: WorkerLaunch) -> dict[str, str]:
    """The worker's ``-D`` properties, in the order the command passes them."""
    properties: dict[str, str] = {
        "match.run.id": launch.run_id,
        "match.best.of": str(launch.best_of),
    }
    if launch.output_file is not None:
        properties["output.file"] = str(launch.output_file)
    _put_records(launch.records, properties)
    _put_pool_rules(launch.decks, properties)
    if launch.progress_file is not None:
        properties["sealed.progress.file"] = str(launch.progress_file)
    _put_altered_cards(launch.records, properties)
    _put_stop(launch.stop, properties)
    _put_sides(launch.decks, properties)
    return properties


def _put_pool_rules(decks: WorkerDecks, properties: dict[str, str]) -> None:
    """Add the exclusion and the decks-only switch."""
    if decks.exclude_cards is not None:
        properties["sealed.exclude.cards"] = str(decks.exclude_cards)
    if decks.decks_only:
        properties["sealed.decks.only"] = "true"


def _put_sides(decks: WorkerDecks, properties: dict[str, str]) -> None:
    """Add the decks files of each side."""
    if decks.side_a is not None:
        properties["side.a.decks.file"] = str(decks.side_a)
    if decks.side_b is not None:
        properties["side.b.decks.file"] = str(decks.side_b)
        properties["side.b.decks.weight"] = str(decks.side_b_weight)


def _put_records(records: WorkerRecords, properties: dict[str, str]) -> None:
    """Add the records directory, the slot and the caps."""
    if records.directory is None:
        return
    properties["effect.records.dir"] = str(records.directory)
    properties["effect.worker.index"] = str(records.worker_index)
    if records.allow_degraded:
        properties["worker.allow.degraded"] = "true"
    if records.collection_caps is not None:
        properties.update(records.collection_caps.as_system_properties())


def _put_altered_cards(records: WorkerRecords, properties: dict[str, str]) -> None:
    """Add the altered-card scripts directory."""
    if records.altered_card_scripts is not None:
        properties["effect.altered.card.scripts"] = str(records.altered_card_scripts)


def _put_stop(stop: WorkerStopProtocol, properties: dict[str, str]) -> None:
    """Add the stop file and the recycle age."""
    if stop.stop_file is not None:
        properties[STOP_FILE_PROPERTY] = str(stop.stop_file)
    if stop.recycle_seconds is not None:
        properties[RECYCLE_SECONDS_PROPERTY] = str(stop.recycle_seconds)
