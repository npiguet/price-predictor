"""``compare_deck_builders`` builds one deck per kept pool with each method and
writes the three files, with the use cases and the Forge connector faked."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import compare_deck_builders as cdb
import numpy as np
import pytest

POOLS = [[f"Card {pool} {card}" for card in range(30)] for pool in range(3)]


class _FakeScorerStore:
    def load_model(self, checkpoint, device):
        return "scorer"


class _FakePickerStore:
    def load_model(self, checkpoint, device):
        return SimpleNamespace(config=SimpleNamespace(embedding_dim=4))


class _FakeBuilderUseCase:
    def _build_one_deck(self, model, names, locator, config):
        assert model == "scorer"
        return SimpleNamespace(cards=names[:2])


class _FakePickerUseCase:
    @staticmethod
    def _check_width(embedding_dim, cache_width, source, cards_path):
        assert embedding_dim == cache_width

    def _build_one_deck(self, picker, embeddings, valid_names):
        return SimpleNamespace(cards=valid_names[:3])


class _FakeForge:
    def build_forge_best_decks(self, pools):
        return [pool[:1] for pool in pools]


def _embeddings(names, locator):
    return {name: np.zeros(4) for name in names}, list(names)


@pytest.fixture
def faked(monkeypatch):
    pools = [SimpleNamespace(cards=cards) for cards in POOLS]
    monkeypatch.setattr(cdb, "_load_pools", lambda args: (Path("pools.txt"), pools))
    monkeypatch.setattr(cdb, "ScorerStore", _FakeScorerStore)
    monkeypatch.setattr(cdb, "PickerStore", _FakePickerStore)
    monkeypatch.setattr(cdb, "BuildDecksUseCase", _FakeBuilderUseCase)
    monkeypatch.setattr(cdb, "PickDecksUseCase", _FakePickerUseCase)
    monkeypatch.setattr(cdb, "EvaluationConnector", _FakeForge)
    monkeypatch.setattr(cdb, "load_pool_embeddings", _embeddings)
    monkeypatch.setattr(cdb, "score_decks", lambda scorer, decks, locator: [0.5] * len(decks))
    monkeypatch.setattr(
        cdb, "format_decks_for_display",
        lambda decks, locator, scores: "\n".join(",".join(d) for d in decks))


def test_each_method_writes_one_deck_per_pool(faked, tmp_path):
    args = cdb._parse_args([
        "--scorer-checkpoint", "scorer.pt", "--picker-checkpoint", "picker.pt",
        "--cards-path", str(tmp_path), "--output-dir", str(tmp_path / "out"),
    ])
    args.output_dir.mkdir()

    assert cdb._run(args) == 0

    for name, width in (("forge-best", 1), ("deck-builder", 2), ("deck-picker", 3)):
        lines = (args.output_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        assert lines == [",".join(pool[:width]) for pool in POOLS]
