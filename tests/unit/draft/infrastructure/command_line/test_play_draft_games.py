"""``play-draft-games``: its --workers, what it refuses, what it echoes and its exit code."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from draft.infrastructure.command_line import build_parser
from draft.infrastructure.drafts_corpus import append_record
from tests.unit.draft.pods import pod


def _parse(*argv: str, corpus="d.jsonl"):
    return build_parser().parse_args(
        ["play-draft-games", "--drafts-path", str(corpus), "--output-path", "g.txt", *argv])


@pytest.mark.parametrize("workers", ["0", "13", "-2"])
def test_an_out_of_range_worker_count_is_a_usage_error(workers):
    with pytest.raises(SystemExit):
        _parse("--workers", workers)


def test_the_default_and_the_edges_are_accepted():
    assert _parse().workers == 12
    assert _parse("--workers", "1").workers == 1
    assert _parse("--workers", "12").workers == 12


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Run the command over a corpus of ``records``: its exit code and the pods it plays,
    ``None`` when it plays none."""

    def run(records, *argv, played=1, interrupted=False):
        handed = []

        def play(_config, pods):
            handed.append(pods)
            return SimpleNamespace(matches_played=played, interrupted=interrupted)

        monkeypatch.setattr("draft.application.play_draft_games.play_draft_games", play)
        corpus = tmp_path / "drafts.jsonl"
        with open(corpus, "w", encoding="utf-8") as out:
            for record in records:
                append_record(out, record)
        args = _parse(*argv, corpus=corpus)
        return args.func(args), handed[0] if handed else None

    return run


_CORPUS = [pod("gen4", "gen1", run_id="a"), pod("forge-full", "gen1", draft_id="d2", run_id="b")]


def test_the_whole_corpus_is_played_and_echoed(command, capsys):
    code, pods = command(_CORPUS)
    assert code == 0
    assert pods.drafters == 4
    out = capsys.readouterr().out
    assert "(2 records, 4 drafters)" in out
    assert "Run ids:     whole corpus\nLabels:      forge-full, gen1, gen4\n" in out
    assert "Pairings:    unbounded (Ctrl-C to stop)" in out
    assert "Matches:     best-of-3, 12 workers, mirrors excluded" in out


@pytest.mark.parametrize(("run_ids", "labels"), [
    (["b"], ["forge-full", "gen1"]), (["a", "b"], ["forge-full", "gen1", "gen4"]),
])
def test_only_the_named_runs_are_played(command, run_ids, labels):
    flags = [part for run_id in run_ids for part in ("--run-id", run_id)]
    assert command(_CORPUS, *flags)[1].labels == labels


def test_a_run_nobody_recorded_is_refused(command, capsys):
    assert command(_CORPUS, "--run-id", "nope") == (2, None)
    assert "matching --run-id nope" in capsys.readouterr().err


def test_a_corpus_without_a_pairing_is_refused_naming_its_labels(command, capsys):
    mirrors = [pod("gen4", "gen4")]
    assert command(mirrors) == (2, None)
    assert "Labels present: gen4. Pass --include-mirrors" in capsys.readouterr().err
    assert command(mirrors, "--include-mirrors")[0] == 0


def test_what_is_checked_and_echoed_is_the_table_that_is_played(command, capsys):
    """Diverted drafters play as ``forge-native``, which is no mirror of ``forge-full``."""
    corpus = [pod(*["forge-full"] * 8, draft_id=f"d{n}") for n in range(20)]
    code, pods = command(corpus, "--forge-native-fraction", "0.5")
    assert code == 0
    assert pods.labels == ["forge-full", "forge-native"]
    assert "Labels:      forge-full, forge-native" in capsys.readouterr().out


@pytest.mark.parametrize(("flag", "value"), [
    ("--best-of", "2"), ("--best-of", "-1"), ("--n-pairings", "0"),
    ("--forge-native-fraction", "1.5"),
])
def test_a_flag_out_of_its_range_is_refused(command, capsys, flag, value):
    assert command(_CORPUS, flag, value) == (2, None)
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(("played", "interrupted", "code"), [
    (10, False, 0), (3, True, 0), (0, True, 130), (0, False, 0),
])
def test_only_an_interrupt_before_the_first_match_is_130(command, played, interrupted, code):
    assert command(_CORPUS, played=played, interrupted=interrupted)[0] == code
