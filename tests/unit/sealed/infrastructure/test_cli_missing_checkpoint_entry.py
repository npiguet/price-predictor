"""A scorer checkpoint without ``best_scorer_accuracy`` makes the sealed commands
that load it exit 2 with the refusal message, not a traceback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure import cli


def _scorer_without_best_scorer_accuracy(path: Path) -> Path:
    torch.save(
        {"model_state_dict": DeckScorer(ScorerConfig()).state_dict(),
         "optimizer_state_dict": {}, "epoch": 7,
         "config": {"d_model": 544, "n_layers": 2, "n_heads": 4,
                    "n_seeds": 4, "d_ff": 1088, "mlp_hidden": 256}},
        path,
    )
    return path


def test_build_decks_exits_2_naming_the_missing_entry(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    scorer = _scorer_without_best_scorer_accuracy(tmp_path / "scorer.pt")
    pools = tmp_path / "pools.txt"
    pools.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "sealed", "build-decks", "--pools-path", str(pools), "--label", "x",
        "--cards-path", str(tmp_path), "--checkpoint", str(scorer),
        "--output", str(tmp_path / "decks.txt"),
    ])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2
    assert "'best_scorer_accuracy'" in capsys.readouterr().err
