"""A picker trained on card embeddings of another width than the stored ones is
refused, with exit 2, before any draft worker starts: its decks would all fail,
and ``generate-draft-data`` would skip draft after draft and record nothing."""

from __future__ import annotations

import subprocess

import pytest

from draft.infrastructure.command_line import build_parser
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from tests.unit.sealed.application.deck_building.card_trees import WIDTH, card_tree, pool_of
from tests.unit.sealed.checkpoint_files import (
    save_picker_checkpoint,
    save_scorer_checkpoint,
    tiny_scorer,
)

_COMMANDS = {
    "generate-draft-data": ["--n-drafts", "1", "--output-path", "{dir}/drafts.jsonl",
                            "--logs-dir", "{dir}/logs"],
    "validate-builder": ["--fresh-pools", "--n-pools", "1"],
}


class _NoJava(subprocess.Popen):
    def __init__(self, command, *args, **options) -> None:
        assert command[0] != "java", "a refused run must not start a worker"
        super().__init__(command, *args, **options)


@pytest.mark.usefixtures("stub_classpath")
@pytest.mark.parametrize("command", sorted(_COMMANDS))
def test_a_picker_of_another_width_is_refused_before_a_worker_starts(
    tmp_path, monkeypatch, capsys, command,
):
    monkeypatch.setattr(subprocess, "Popen", _NoJava)
    card_tree(tmp_path / "cards", pool_of("a"))
    save_scorer_checkpoint(tmp_path / "scorer.pt", tiny_scorer())
    save_picker_checkpoint(tmp_path / "picker.pt", DeckPicker(
        DeckPickerConfig(embedding_dim=WIDTH + 16, n_layers=1, n_heads=2)))
    args = build_parser().parse_args([
        command, "--scorer-checkpoint", str(tmp_path / "scorer.pt"),
        "--picker-checkpoint", str(tmp_path / "picker.pt"),
        "--cards-path", str(tmp_path / "cards"),
        *(flag.format(dir=tmp_path) for flag in _COMMANDS[command])])

    assert args.func(args) == 2
    assert f"expects {WIDTH + 16}-wide card embeddings" in capsys.readouterr().err
