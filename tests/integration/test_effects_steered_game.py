"""One real steered game (FR-058d).

A steered altered-card round's deck names the rule it is aimed at in a fourth
deck-file column, and the worker stamps every record of a game with its two
decks' rules as ``aimed_at``, in place of the run's list. Checked here against
a real Forge worker playing a staged altered-card tree: the sidecar pass stages the
tree and writes its loadable list, and the worker reads the four-field deck
file.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path

import pytest

from effects.application.collect_altered_cards import (
    LOADABLE_FILE,
    BarredSources,
    generate_altered_cards,
)
from effects.domain.records import is_game_end
from effects.infrastructure.deck_file import write_deck_file
from effects.infrastructure.one_shot_workers import write_altered_card_sidecars
from effects.infrastructure.shard_io import read_records
from price_predictor.infrastructure.jvm_processes import kill_process_tree
from sealed.domain.collection_caps import CollectionCaps
from sealed.infrastructure.forge_workers import (
    MatchWorkerConnector,
    WorkerDecks,
    WorkerLaunch,
    WorkerRecords,
    WorkerStopProtocol,
)
from tests.integration.conftest import POLL_SECONDS, require_jar, stop_file_for, stop_worker

pytestmark = pytest.mark.integration

_BOLT = (
    "Name:Steered Bolt\nManaCost:R\nTypes:Instant\n"
    "A:SP$ DealDamage | Cost$ R | ValidTgts$ Any | NumDmg$ 3 | "
    "SpellDescription$ CARDNAME deals 3 damage to any target.\n"
    "Oracle:Steered Bolt deals 3 damage to any target.\n"
)

#: A game of burn spells ends in a few turns; the rest is a cold JVM's startup.
_GAME_SECONDS = 300


def _unstage(tmp_path: Path) -> None:
    """Take this test's altered card back out of Forge's custom-cards directory:
    staging an empty tree clears what the last staging listed."""
    empty = tmp_path / "no-altered-cards"
    empty.mkdir()
    write_altered_card_sidecars(empty)


def _write_steered_decks(tmp_path: Path, altered_card: str) -> Path:
    decks_file = tmp_path / "decks.txt"
    write_deck_file(
        [
            [altered_card] * 23 + ["Mountain"] * 17,
            [altered_card] * 23 + ["Mountain"] * 16 + ["Forest"],
        ],
        decks_file,
        label="altered-card",
        rules=["704.5f", "702.19b"],
    )
    assert all(len(line.split(";")) == 4 for line in decks_file.read_text().splitlines())
    return decks_file


def _start_steered_worker(
    decks_file: Path, records_dir: Path, altered_cards_dir: Path, progress_file: Path,
) -> subprocess.Popen:
    return MatchWorkerConnector().start(launch=WorkerLaunch(
        None,
        run_id=str(uuid.uuid4()),
        best_of=1,
        decks=WorkerDecks(side_a=decks_file, side_b=decks_file, decks_only=True),
        records=WorkerRecords(
            directory=records_dir,
            worker_index=0,
            # An altered-card run aims at no rule of its own: the decks' rules replace it.
            collection_caps=CollectionCaps(aimed_at=()),
            altered_card_scripts=altered_cards_dir,
        ),
        stop=WorkerStopProtocol(stop_file=stop_file_for(records_dir)),
        progress_file=progress_file,
    ))


def _wait_for_a_finished_game(process: subprocess.Popen, progress_file: Path) -> None:
    deadline = time.monotonic() + _GAME_SECONDS
    while time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
        if process.poll() is not None:
            pytest.fail(f"worker exited early with {process.returncode}")
        if progress_file.exists() and progress_file.read_text(encoding="utf-8").strip():
            return
    pytest.fail("no game finished inside the window")


def _assert_steered_markers(records: list, altered_card: str) -> None:
    # The finished game's marker is stamped as the game's records are: the
    # decks' rules, the run's mode, the board the game ended on.
    markers = [record for record in records if is_game_end(record)]
    assert markers, "the finished game wrote no game-end marker"
    for marker in markers:
        assert marker.aimed_at == ("702.19b", "704.5f"), marker.aimed_at
        assert marker.mode is records[0].mode, marker.record_id
        assert marker.state is not None and marker.state.players, marker.record_id
        assert altered_card in {entity.name for entity in marker.state.entities}


def test_a_steered_games_records_carry_its_decks_rules(tmp_path: Path) -> None:
    require_jar()
    source = tmp_path / "cards"
    source.mkdir()
    (source / "steered_bolt.txt").write_text(_BOLT, encoding="utf-8")
    altered_cards_dir = tmp_path / "altered-cards"
    altered_cards = generate_altered_cards(source, altered_cards_dir, BarredSources(frozenset()))
    assert altered_cards, "no altered card was generated from a perturbable script"
    altered_card = altered_cards[0].name

    records_dir = tmp_path / "records"
    records_dir.mkdir()
    progress_file = tmp_path / "progress.txt"
    decks_file = _write_steered_decks(tmp_path, altered_card)

    stop_file = stop_file_for(records_dir)
    process = None
    try:
        assert write_altered_card_sidecars(altered_cards_dir) == 0, "AlteredCardSidecarMain failed"
        loadable = (altered_cards_dir / LOADABLE_FILE).read_text(encoding="utf-8").splitlines()
        assert altered_card in loadable

        process = _start_steered_worker(decks_file, records_dir, altered_cards_dir, progress_file)
        _wait_for_a_finished_game(process, progress_file)
        # The game in progress is played to its end and its marker written.
        stop_worker(process, stop_file)
    finally:
        if process is not None:
            kill_process_tree(process)
        _unstage(tmp_path)

    records = list(read_records(records_dir))
    assert records, "the steered game wrote no record"
    assert {record.aimed_at for record in records} == {("702.19b", "704.5f")}
    names = {entity.name for record in records for entity in record.state.entities}
    assert altered_card in names, f"the altered card never reached a record; saw {sorted(names)}"
    _assert_steered_markers(records, altered_card)
