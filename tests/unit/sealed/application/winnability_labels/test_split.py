"""The training/validation split of the labelled cards."""

from __future__ import annotations

from sealed.application.winnability_labels import LABEL_NAMES, split_cards


def _shrunk(**values: float) -> tuple[float | None, ...]:
    """A card's shrunk labels: those named, and a ``played_rate``, which no card lacks."""
    return tuple({"played_rate": 0.6, **values}.get(name) for name in LABEL_NAMES)


def test_every_card_is_on_one_side_and_a_fifth_is_held_out():
    cards = {f"c{i}": _shrunk(play_score=i / 100.0) for i in range(50)}
    training, validation = split_cards(cards)
    assert sorted(training + validation) == sorted(cards)
    assert len(validation) == 10
    assert split_cards(cards) == (training, validation)


def test_a_card_without_play_score_is_stratified_on_its_next_label():
    """Ten cards low on ``draw_score`` are a stratum with the ten low on
    ``play_score``, so each quarter of the forty cards gives a fifth."""
    low = {f"low{i}": _shrunk(draw_score=-0.5 - i / 100) for i in range(10)}
    others = {f"c{i}": _shrunk(play_score=i / 100) for i in range(30)}
    _, validation = split_cards({**low, **others})
    assert len([name for name in validation if name.startswith("low")]) == 2
    assert len(validation) == 8


def test_the_cards_with_no_signed_label_are_a_stratum_of_their_own():
    """A ``played_rate`` says nothing of a card's worth, and does not count as one."""
    cards = {f"x{i}": _shrunk() for i in range(10)}
    cards |= {f"c{i}": _shrunk(play_score=0.5) for i in range(10)}
    _, validation = split_cards(cards)
    assert sorted(name[0] for name in validation) == ["c", "c", "x", "x"]


def test_a_few_cards_still_leave_one_to_validate_on():
    cards = {"a": _shrunk(draw_score=0.5), "b": _shrunk(play_score=0.7),
             "c": _shrunk(play_score=-0.3)}
    training, validation = split_cards(cards)
    assert (len(training), len(validation)) == (2, 1)
    assert split_cards({}) == ([], [])
