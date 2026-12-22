"""What ``train-encoder`` says of the cards it has no converted text for."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sealed.application.train_encoder import TrainEncoderConfig
from sealed.application.train_encoder._run import _labels_from_corpus
from sealed.infrastructure.card_files import ConvertedCards


@pytest.fixture
def logged(tmp_path, capsys):
    """The lines logged while labelling one game played with ``names``, of
    which only Known has converted text."""
    def _logged(names: list[str]) -> list[str]:
        (tmp_path / "k").mkdir()
        (tmp_path / "k" / "known.txt").write_text("name: Known\n", encoding="utf-8")
        (tmp_path / "cards-played.txt").write_text(
            f"2026-05-03T14:22:01Z;run;BLB;a;b;{'|'.join(names)};;;;A;A\n", encoding="utf-8")
        _labels_from_corpus(TrainEncoderConfig(
            cards_played_path=tmp_path / "cards-played.txt", cards_folder=tmp_path,
            vocab_path=Path("unread"), model_output_dir=Path("unread"),
            winnability_labels_path=tmp_path / "labels.txt",
        ), ConvertedCards(tmp_path))
        lines = capsys.readouterr().out.splitlines()
        return [re.sub(r"^\[[^]]*\] ", "", line) for line in lines]

    return _logged


def test_the_cards_dropped_are_named(logged, tmp_path):
    assert logged(["Known", "Llanowar Elves", "Counterspell"]) == [
        f"Reading {tmp_path / 'cards-played.txt'}",
        "Aggregated counters for 3 card(s)",
        "WARNING: 2 card(s) referenced by cards-played.txt have no converted .txt under the "
        "cards folder; dropping them from training. First 2: Counterspell, Llanowar Elves. "
        "Run python -m price_predictor convert to add them.",
        "Continuing with 1 card(s) after dropping 2",
        "Built label map: 1 card(s) with wins_when_in_deck + losses_when_in_deck > 0",
        f"Wrote winnability-label snapshot to {tmp_path / 'labels.txt'}",
    ]


def test_nothing_is_said_when_every_card_has_its_text(logged):
    assert not any("WARNING" in line or "Continuing" in line for line in logged(["Known"]))


def test_only_the_first_twenty_are_named(logged):
    (warning,) = [line for line in logged(["Known", *(f"Card {i:02}" for i in range(30))])
                  if line.startswith("WARNING")]
    assert "Card 19 (and 10 more)" in warning
    assert "Card 20" not in warning
