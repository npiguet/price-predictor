"""``validate-builder``: where its pools come from, and what it prints."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.infrastructure.command_line import build_parser

_FLAGS = ["validate-builder", "--scorer-checkpoint", "s.pt", "--picker-checkpoint", "p.pt",
          "--cards-path", "cards"]


@pytest.mark.parametrize(("source", "pools_from"), [
    (["--pools-from", "d.jsonl"], Path("d.jsonl")), (["--fresh-pools"], None),
])
def test_the_report_is_printed_for_the_pools_named(source, pools_from, monkeypatch, capsys):
    handed = []
    monkeypatch.setattr(
        "draft.application.validate_builder.validate_builder",
        lambda config: handed.append(config) or "the report")
    args = build_parser().parse_args([*_FLAGS, *source, "--n-pools", "50"])
    assert args.func(args) == 0
    assert (handed[0].pools_from, handed[0].n_pools) == (pools_from, 50)
    assert capsys.readouterr().out == "the report\n"


@pytest.mark.parametrize("sources", [[], ["--pools-from", "x", "--fresh-pools"]])
def test_exactly_one_source_of_pools_is_named(sources):
    with pytest.raises(SystemExit):
        build_parser().parse_args([*_FLAGS, *sources])
