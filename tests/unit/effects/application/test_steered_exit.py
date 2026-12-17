"""The steered round's exit code when it plays nothing (contracts/cli.md,
``collect-altered-cards``: 0 when every unit was already done, 1 when units remain
that no deck could hold), and the reason a stalled round is refused with."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from effects.application import steered_altered_cards
from effects.application.collect_altered_cards import AlteredCardRound, CollectAlteredCardsConfig
from effects.application.steered_altered_cards import (
    SteeredRoundStalled,
    SteerOutcome,
    collect_steered,
)
from effects.domain.card_printings import ExcludedCards
from tests.unit.effects.application.test_steered_altered_cards import _steer, world  # noqa: F401


def test_short_pairs_with_no_altered_card_to_make_is_not_an_outcome_of_nothing_short(
    world, monkeypatch,  # noqa: F811
):
    world[0].altered_cards = lambda pairs, counts, total: []
    outcome, played, _ = _steer(world, monkeypatch, MagicMock())
    assert outcome is SteerOutcome.NO_ALTERED_CARD and played == []


def test_no_short_pair_left_is_nothing_short(world, monkeypatch):  # noqa: F811
    world[1]["rules"]["702.2b"]["does_not_fire"]["forge_ai"] = 500
    outcome, _, _ = _steer(world, monkeypatch, MagicMock())
    assert outcome is SteerOutcome.NOTHING_SHORT


def _exit_of(outcome, monkeypatch, tmp_path, world_):  # noqa: F811
    import json

    _, counts, rules = world_
    counts_path = tmp_path / "counts.json"
    counts_path.write_text(json.dumps(counts), encoding="utf-8")
    monkeypatch.setattr(steered_altered_cards, "unstage_altered_cards", MagicMock())
    monkeypatch.setattr(steered_altered_cards, "steer", lambda *args: outcome)
    monkeypatch.setattr(steered_altered_cards, "finish", lambda *a, **k: 0)
    # The round's exclusions, which would read --forge-editions-path, by
    # default the Forge checkout beside the working directory.
    monkeypatch.setattr(steered_altered_cards, "excluded_cards", lambda config: ExcludedCards())
    config =CollectAlteredCardsConfig(
        round=AlteredCardRound.STEERED, rule_counts=counts_path, rules_dir=rules,
        forge_cards_path=tmp_path / "cardsfolder", effect_records=tmp_path / "records",
        altered_card_scripts=tmp_path / "altered-card-scripts", cards_folders=(tmp_path / "none",),
    )
    return collect_steered(config, [])


def test_a_round_with_short_pairs_and_no_altered_card_is_refused_with_its_reason(
    world, monkeypatch, tmp_path, fake_supervisor,  # noqa: F811
):
    with pytest.raises(SteeredRoundStalled, match="no altered card could be made"):
        _exit_of(SteerOutcome.NO_ALTERED_CARD, monkeypatch, tmp_path, world)


def test_the_collectors_exit_one_on_a_stalled_steered_round_and_keep_the_reason():
    from effects.infrastructure.cli_collectors import run_collect_altered_cards

    assert run_collect_altered_cards.exit_codes[
        "effects.application.steered_altered_cards.SteeredRoundStalled"] == 1


def test_a_round_with_nothing_short_exits_zero(
    world, monkeypatch, tmp_path, fake_supervisor,  # noqa: F811
):
    assert _exit_of(SteerOutcome.NOTHING_SHORT, monkeypatch, tmp_path, world) == 0
