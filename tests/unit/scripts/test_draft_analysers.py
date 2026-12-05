"""The draft analysers: the lane report covers the agents the corpus seated, the
quality scale states its true median, and a missing match file is an error."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import analyze_lane_discipline as lanes
import analyze_pick_quality as quality
import analyze_winrates as winrates
import pytest


def _walk(seats: dict[str, int]) -> SimpleNamespace:
    return SimpleNamespace(drafters=Counter(seats))


def test_the_reported_agents_are_those_the_corpus_seated_in_name_order():
    assert lanes.reported_agents(_walk({"gen4": 2, "forge-full": 1, "gen3": 1}), None) == (
        "forge-full", "gen3", "gen4")


def test_agents_narrows_the_lane_report():
    assert lanes.reported_agents(_walk({"gen4": 2, "gen1": 1}), ("gen1", "gen4")) == (
        "gen1", "gen4")


def test_an_agent_the_corpus_never_seated_has_no_lane_row():
    # It used to be reported, and its per-draft rates divided by zero seats.
    assert lanes.reported_agents(_walk({"gen4": 2, "gen1": 1}), ("gen4", "nobody")) == ("gen4",)


def test_the_quality_scale_states_the_median_of_an_even_count(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(quality, "_require_winnability_labels", lambda path: None)
    monkeypatch.setattr(quality, "play_score",
                        lambda path: {"a": 0.0, "b": 0.2, "c": 0.4, "d": 0.6})
    args = argparse.Namespace(quality="winnability-labels", winnability_labels=tmp_path)
    quality._quality_scale(args, [])
    assert "median +0.300" in capsys.readouterr().out


def test_a_missing_match_file_exits_non_zero(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["analyze_winrates.py", str(tmp_path / "none.txt"),
                                     "--cards-path", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_:
        winrates.main()
    assert "Not found" in str(exit_.value.code)


@pytest.mark.parametrize(("cost", "colours"), [
    ("{2}{W/B}{U}", "WUB"),          # a hybrid beside a coloured pip: every colour
    ("{W}{U}{B/P}{R}{G}", "WUBRG"),
    ("{2/W}{2/W}{2/W}", "W"),
    ("{2}", ""),
])
def test_the_colour_resolver_reads_every_symbol_of_the_cost(cost, colours):
    from draft_corpus_common import ColourResolver

    from price_predictor.domain.card_text import ConvertedCardText

    text = ConvertedCardText(f"name: some card\nmana cost: {cost}\ntypes: instant")
    resolver = ColourResolver(Path("."))
    resolver._locator = SimpleNamespace(load_text=lambda name: text)
    assert resolver("Some Card") == frozenset(colours)


def _draft_probe_lib():
    import importlib.util

    path = Path(__file__).parents[3] / "scripts" / "draft_probes" / "probe_lib.py"
    spec = importlib.util.spec_from_file_location("draft_probe_lib", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def test_a_deck_lane_tie_is_broken_by_colour_letter_not_deck_order():
    colours = {"red one": frozenset("R"), "blue one": frozenset("U"),
               "white one": frozenset("W"), "green one": frozenset("G")}
    deck = ["red one", "red one", "green one", "blue one", "white one"]
    # R leads; G, U and W tie for second: the letter order picks G.
    assert _draft_probe_lib().deck_lane(deck, colours.__getitem__) == frozenset("RG")
    assert _draft_probe_lib().deck_lane(deck[::-1], colours.__getitem__) == frozenset("RG")


def test_the_corpus_arguments_read_each_drafts_value_as_a_labelled_corpus():
    import argparse

    from draft_corpus_common import Corpus, add_corpus_arguments, agents_from

    parser = argparse.ArgumentParser()
    add_corpus_arguments(parser)
    parser.add_argument("--agents")
    args = parser.parse_args(["--drafts", "field at T = runs/a.jsonl", "--drafts", "runs/b.jsonl",
                              "--cards-path", "cards", "--agents", "gen4, gen1"])
    assert args.drafts == [Corpus("field at T", Path("runs/a.jsonl")),
                           Corpus("b", Path("runs/b.jsonl"))]
    assert agents_from(args) == ("gen4", "gen1")
    assert agents_from(argparse.Namespace(agents=None)) is None
