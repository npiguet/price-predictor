"""``build-decks`` and ``pick-decks``, from their flags to the decks file."""

from __future__ import annotations

from pathlib import Path

import pytest

from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_search import DeckSearchSettings
from sealed.infrastructure.command_line import build_parser
from tests.unit.sealed.application.deck_building.card_trees import WIDTH, card_tree, pool_of
from tests.unit.sealed.checkpoint_files import (
    save_picker_checkpoint,
    save_scorer_checkpoint,
    tiny_scorer,
)


def _run(root: Path, command: str, *extra: str) -> int:
    """Run ``command`` over the pools, cards and checkpoint of ``root``."""
    model = "--checkpoint" if command == "build-decks" else "--picker-checkpoint"
    args = build_parser().parse_args([
        command, "--pools-path", str(root / "pools.txt"), "--label", "gen-test",
        model, str(root / "model.pt"), "--cards-path", str(root / "cards"),
        "--output", str(root / "out" / "decks.txt"), *extra])
    return args.func(args)


@pytest.fixture
def one_pool(tmp_path):
    """A pools file of one pool, its cards, and either model's checkpoint."""
    pool = pool_of("a")
    card_tree(tmp_path / "cards", pool)
    (tmp_path / "pools.txt").write_text(f"RVR;{'|'.join(pool)}\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def scorer(one_pool) -> Path:
    save_scorer_checkpoint(one_pool / "model.pt", tiny_scorer())
    return one_pool


def _save_picker(root: Path, width: int = WIDTH) -> None:
    save_picker_checkpoint(root / "model.pt", DeckPicker(
        DeckPickerConfig(embedding_dim=width, n_layers=1, n_heads=2)))


def test_the_four_search_flags_reach_the_search(scorer, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "sealed.application.deck_building.Builder.searching",
        lambda _scorer, _cards, settings: seen.append(settings),
    )
    monkeypatch.setattr("sealed.application.deck_building.generate_decks", lambda *_args: [])

    assert _run(scorer, "build-decks", "--sa-temperature", "0.5", "--sa-cooling", "0.7",
                "--sa-max-iterations", "3", "--restarts", "color-pairs") == 0
    assert _run(scorer, "build-decks") == 0
    assert seen == [
        DeckSearchSettings(temperature=0.5, cooling=0.7, max_iterations=3, restarts="color-pairs"),
        DeckSearchSettings(temperature=0.8, cooling=0.85, max_iterations=200, restarts=1),
    ]


def test_build_decks_prints_the_decks_it_built(scorer, capsys):
    assert _run(scorer, "build-decks", "--sa-max-iterations", "1", "--print-decks") == 0
    printed = capsys.readouterr().out
    assert "=== Deck 1  score=" in printed
    assert printed.splitlines().count("Forest") == 17
    assert printed.endswith(f"Wrote 1 decks to {scorer / 'out' / 'decks.txt'}\n")


def test_print_decks_prints_nothing_for_a_run_that_built_none(scorer, capsys):
    (scorer / "pools.txt").write_text("RVR;a1|a2\n", encoding="utf-8")
    assert _run(scorer, "build-decks", "--print-decks") == 0
    done, wrote = capsys.readouterr().out.splitlines()[-2:]
    assert "Done: 0 decks written" in done
    assert wrote.startswith("Wrote 0 decks")


def test_pick_decks_writes_a_labelled_deck_of_40_cards(one_pool):
    _save_picker(one_pool)
    assert _run(one_pool, "pick-decks") == 0
    label, set_code, cards = (
        (one_pool / "out" / "decks.txt").read_text(encoding="utf-8").strip().split(";"))
    assert (label, set_code, len(cards.split("|"))) == ("gen-test", "RVR", 40)


def test_a_picker_of_another_width_leaves_the_output_file_alone(one_pool, capsys):
    _save_picker(one_pool, WIDTH + 16)
    output = one_pool / "out" / "decks.txt"
    output.parent.mkdir()
    output.write_text("gen-1;RVR;kept\n", encoding="utf-8")
    assert _run(one_pool, "pick-decks") == 2
    assert f"expects {WIDTH + 16}-wide card embeddings" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "gen-1;RVR;kept\n"


@pytest.mark.parametrize("command", ["build-decks", "pick-decks"])
def test_a_missing_checkpoint_exits_2_and_writes_nothing(one_pool, capsys, command):
    assert _run(one_pool, command) == 2
    assert "model.pt" in capsys.readouterr().err
    assert not (one_pool / "out").exists()
