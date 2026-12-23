"""``analyze-generated-decks``: its flags, and an agent the corpus does not have."""

from __future__ import annotations

import pytest

from draft.infrastructure.command_line import build_parser
from draft.infrastructure.drafts_corpus import append_record
from tests.unit.draft.pods import pod


def test_an_agent_must_be_named():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["analyze-generated-decks"])


def test_an_agent_without_decks_exits_2_naming_those_there_are(tmp_path, capsys):
    corpus = tmp_path / "drafts.jsonl"
    with open(corpus, "w", encoding="utf-8") as out:
        append_record(out, pod("gen-3", "forge-full"))
    args = build_parser().parse_args([
        "analyze-generated-decks", "--agent", "gen-9", "--drafts-path", str(corpus),
        "--cards-path", "cards"])
    assert args.func(args) == 2
    assert "Available agents: forge-full, gen-3" in capsys.readouterr().err
