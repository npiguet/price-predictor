"""``compare_deck_builders`` builds one deck per kept pool with each method and
writes the three files, with the builders and the Forge connector faked."""

from __future__ import annotations

from pathlib import Path

import compare_deck_builders as cdb
import pytest

from sealed.domain.deck import SealedPool
from sealed.domain.deck_search import DeckSearchSettings

POOLS = [[f"Card {pool} {card}" for card in range(30)] for pool in range(3)]


class _FakeBuilder:
    """Builds a deck of a pool's first ``size`` cards."""

    def __init__(self, size: int) -> None:
        self._size = size

    @classmethod
    def searching(cls, scorer, cards, settings):
        assert scorer == "scorer"
        assert settings == DeckSearchSettings(temperature=0.8, cooling=0.85, max_iterations=200)
        return cls(2)

    @classmethod
    def picking(cls, picker_checkpoint, cards):
        assert picker_checkpoint == Path("picker.pt")
        return cls(3)

    def can_build(self, pool):
        return len(pool) > 10

    def build(self, pool):
        return pool[: self._size]


class _FakeForge:
    def build_forge_best_decks(self, pools):
        return [pool[:1] for pool in pools]


@pytest.fixture
def faked(monkeypatch):
    pools = [SealedPool("RVR", cards) for cards in (POOLS[0], ["too", "small"], *POOLS[1:])]
    monkeypatch.setattr(cdb, "_load_pools", lambda args: pools)
    monkeypatch.setattr(cdb, "load_scorer", lambda _checkpoint, _device: "scorer")
    monkeypatch.setattr(cdb, "Builder", _FakeBuilder)
    monkeypatch.setattr(cdb, "PlaytestConnector", _FakeForge)
    monkeypatch.setattr(cdb, "score_decks", lambda scorer, decks, cards: [0.5] * len(decks))
    monkeypatch.setattr(
        cdb, "format_decks_for_display",
        lambda decks, cards, scores: "\n".join(",".join(d) for d in decks))


def test_each_method_writes_one_deck_per_buildable_pool(faked, tmp_path):
    args = cdb._parse_args([
        "--scorer-checkpoint", "scorer.pt", "--picker-checkpoint", "picker.pt",
        "--cards-path", str(tmp_path), "--output-dir", str(tmp_path / "out"),
    ])
    args.output_dir.mkdir()

    assert cdb._run(args) == 0

    for name, width in (("forge-best", 1), ("deck-builder", 2), ("deck-picker", 3)):
        lines = (args.output_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        assert lines == [",".join(pool[:width]) for pool in POOLS]
