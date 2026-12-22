"""``WinnabilityLabelTable``: from a corpus' games to each card's labels and weights."""

from __future__ import annotations

import pytest

from sealed.application.winnability_labels import LABEL_NAMES, WinnabilityLabelTable
from sealed.domain.match import CardsPlayedRow, Side
from sealed.infrastructure.card_files import ConvertedCards


def _game(played: str, not_played: str, *, won: bool, first: bool) -> CardsPlayedRow:
    """A game of side A's cards, one letter each, against an empty side B."""
    return CardsPlayedRow(
        timestamp="2026-05-03T14:22:01Z", run_id="run", set_code="BLB",
        method_a="forge-best", method_b="forge-3sub",
        cards_played_a=list(played), cards_not_played_a=list(not_played),
        cards_played_b=[], cards_not_played_b=[],
        winner=Side.A if won else Side.B, starter=Side.A if first else Side.B,
    )


#: Red Bolt is played in three games of four; Ghost, seen once, has no converted text.
_GAMES = [
    _game("b", "", won=True, first=True),
    _game("b", "", won=True, first=True),
    _game("b", "", won=False, first=True),
    _game("", "bg", won=False, first=False),
]


@pytest.fixture
def cards(tmp_path) -> ConvertedCards:
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "b.txt").write_text("name: b\nmana cost: {R}\n", encoding="utf-8")
    return ConvertedCards(tmp_path)


def _table(cards, shrinkage_k: float = 1.0) -> WinnabilityLabelTable:
    return WinnabilityLabelTable.from_games(iter(_GAMES), cards, shrinkage_k)


def test_shrunk_labels_and_weights_follow_the_label_names(cards):
    table = _table(cards)
    labels = dict(zip(LABEL_NAMES, table.shrunk("b")))
    assert labels == {
        "play_score": pytest.approx((2 - 1) / (3 + 1)),
        "draw_score": pytest.approx(0.0),
        "played_rate": pytest.approx((3 + 0.5) / (4 + 1)),
        "cast_lift": pytest.approx((2 + 0.5) / (3 + 1) - (0 + 0.5) / (1 + 1)),
        "color_lift_W": None, "color_lift_U": None, "color_lift_B": None,
        "color_lift_R": pytest.approx(0.0), "color_lift_G": None,
    }
    assert dict(zip(LABEL_NAMES, table.weights("b"))) == {
        "play_score": 3 / 4, "draw_score": 1 / 2, "played_rate": 4 / 5, "cast_lift": 1 / 2,
        "color_lift_W": 0.0, "color_lift_U": 0.0, "color_lift_B": 0.0,
        "color_lift_R": 4 / 5, "color_lift_G": 0.0,
    }


def test_a_card_without_converted_text_can_be_dropped(cards):
    table = _table(cards)
    assert (sorted(table), len(table)) == (["b", "g"], 2)
    assert table.drop_cards_without_text(cards) == ["g"]
    assert (list(table), len(table)) == (["b"], 1)
    assert table.drop_cards_without_text(cards) == []


def test_the_snapshot_holds_counts_and_raw_and_shrunk_labels(cards, tmp_path):
    path = tmp_path / "made" / "winnability-labels.txt"
    _table(cards).write_snapshot(path)
    _, best, last = path.read_text(encoding="utf-8").splitlines()
    assert best == (
        "b;2;2;1;2;0.33333;0.25000;0.00000;0.00000;0.75000;0.70000;0.66667;0.37500"
        ";;;;;;;0.00000;0.00000;;")
    assert last == "g;0;0;0;1;;;0.00000;0.00000;0.00000;0.25000;;;;;;;;;0.00000;0.00000;;"
