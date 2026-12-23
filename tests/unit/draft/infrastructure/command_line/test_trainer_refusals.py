"""What an offline trainer refuses once it runs ends its command with exit 2 and
one ``Error:`` line, not a traceback."""

from __future__ import annotations

import pytest

from draft.infrastructure.command_line import build_parser

_FRESH = ["--drafts-path", "d.jsonl", "--cards-path", "cards", "--checkpoint-dir", "run"]


@pytest.mark.parametrize("command", [
    ["train-draft-agent"],
    ["train-draft-agent-rl", "--checkpoint", "ref.pt", "--learner-agents", "gen-2",
     "--rollout-temperature", "1.0"],
], ids=lambda command: command[0])
def test_lr_annealing_that_cannot_pre_empt_the_early_stop(command, capsys):
    args = build_parser().parse_args(
        [*command, *_FRESH, "--patience", "30", "--lr-decay-patience", "30"])
    assert args.func(args) == 2
    assert capsys.readouterr().err.startswith("Error: --lr-decay-patience")


@pytest.mark.parametrize("flags", [
    ["--resume", "x.pt", "--n-layers", "6"], ["--resume", "a.pt", "--checkpoint", "b.pt"],
], ids=["an architecture beside a checkpoint", "two starts"])
def test_flags_that_contradict_a_start(flags):
    args = build_parser().parse_args(["train-draft-agent", *flags])
    assert args.func(args) == 2
