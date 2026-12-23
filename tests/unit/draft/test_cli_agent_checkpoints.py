"""The agents ``generate-draft-data`` is given: which flags it refuses, with exit 2."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.infrastructure.cli import build_parser

_FLAGS = ["generate-draft-data", "--n-drafts", "1", "--scorer-checkpoint", "s.pt",
          "--picker-checkpoint", "p.pt", "--cards-path", "cards", "--output-path", "d.jsonl",
          "--logs-dir", "logs"]


def _run(*flags: str) -> int:
    args = build_parser().parse_args([*_FLAGS, *flags])
    return args.func(args)


def test_a_label_is_bound_to_its_path_and_a_bare_path_is_the_draft_agent(monkeypatch):
    handed = []
    monkeypatch.setattr("draft.application.generate_draft_data.GenerateDraftDataSupervisor.run",
                        lambda self: handed.append(self._config))
    assert _run("--agent-checkpoint", "a=models/a.pt", "--agent-checkpoint", "latest.pt") == 0
    assert handed[0].agent_checkpoints == {
        "a": Path("models/a.pt"), "draft-agent": Path("latest.pt")}


@pytest.mark.parametrize(("specs", "message"), [
    (["=nopath.pt"], "must be 'LABEL=PATH' or a bare PATH"),
    (["a="], "must be 'LABEL=PATH' or a bare PATH"),
    (["a=x.pt", "a=y.pt"], "duplicate --agent-checkpoint label 'a'"),
])
def test_a_malformed_or_repeated_binding_is_refused(specs, message, capsys):
    flags = [part for spec in specs for part in ("--agent-checkpoint", spec)]
    assert _run(*flags) == 2
    assert message in capsys.readouterr().err


def test_sampling_needs_a_positive_temperature(capsys):
    assert _run("--pick-mode", "sample", "--temperature", "0") == 2
    assert "--temperature must be > 0" in capsys.readouterr().err
