"""A game with an altered card on its board whose sidecar prints a held-out text is
held out whole, as a held-out card's game is."""

from __future__ import annotations

from dataclasses import replace

from effects.domain.provenance import ProvenanceKey
from effects.infrastructure.shard_io import read_records
from tests.unit.effects.application.build_corpus_support import (
    _HELD_OUT_TEXT,
    _SHOCK_KEY,
    _Card,
    _resolution,
    _write_card,
    _write_corpus,
)
from tests.unit.effects.file_builders import write_ended_shard
from tests.unit.effects.record_builders import lines_of, make_entity

_ALTERED_CARD_FILE = "altered-card-scripts/held_altered_card.txt"
_ALTERED_CARD_KEY = ProvenanceKey(_ALTERED_CARD_FILE, 0, "spell", 0)
_OTHER_FILE = "altered-card-scripts/plain_altered_card.txt"
_OTHER_KEY = ProvenanceKey(_OTHER_FILE, 0, "spell", 0)
#: Games of each kind: enough that some of the plain ones train, whatever the
#: hash puts in the game-disjoint stratum.
_GAMES = 8


def _game_with_altered_card_on_board(game: str, altered_card: ProvenanceKey) -> list:
    """Three resolutions through a plain card, and an altered card's line on the
    board of one of them: never the acting line."""
    records = [_resolution(f"{game}.{n}", game, ability=(_SHOCK_KEY,)) for n in range(3)]
    board = make_entity("E0", "Some Altered", lines=lines_of(printed=(altered_card,)))
    state = replace(records[0].state, entities=(*records[0].state.entities, board))
    records[0] = replace(records[0], state=state)
    return records


def _build(tmp_path):
    root = tmp_path / "source"
    fixture = _write_corpus(root)
    _write_card(root, _Card(_ALTERED_CARD_FILE, "Held Altered", _HELD_OUT_TEXT))
    _write_card(
        root, _Card(_OTHER_FILE, "Plain Altered", "deals 4 damage to each opponent"),
    )
    write_ended_shard(fixture.records / "full-strength" / "run.0-v.jsonl.gz", [
        *(record for n in range(_GAMES) for record in
          _game_with_altered_card_on_board(f"g-held-{n}", _ALTERED_CARD_KEY)),
        *(record for n in range(_GAMES) for record in
          _game_with_altered_card_on_board(f"g-plain-{n}", _OTHER_KEY)),
    ])
    return fixture.build(
        tmp_path / "curated", altered_card_scripts=str(root / "altered-card-scripts"),
    )


def test_a_training_game_with_a_held_out_altered_card_on_its_board_is_not_trained_on(tmp_path):
    store = _build(tmp_path)

    trained = {record.game_id for record in read_records(store.training_dir)}

    assert not {game for game in trained if game.startswith("g-held-")}
    assert {game for game in trained if game.startswith("g-plain-")}, (
        "an altered card printing no held-out text holds nothing out")
