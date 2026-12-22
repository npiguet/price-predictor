"""Composition-stats engine + sealed CLI wiring (analyze-generated-decks)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sealed.application.analyze_generated_decks import analyze_decks
from sealed.domain.deck import Deck, GeneratedDeck
from sealed.infrastructure.command_line import build_parser
from tests.unit.sealed.commands import handler

#: The converted cards the decks play: name, mana cost, types.
_CARDS = {
    "Bear": ("{G}{W}", "creature"),
    "Bolt": ("{R}", "instant"),
    "Tower": (None, "land"),
    "Pebble": ("{0}", "artifact"),
    "Titan": ("{7}", "creature"),
    "Colossus": ("{12}", "creature"),
}


@pytest.fixture
def report(tmp_path, capsys):
    """The lines ``analyze_decks`` prints for one deck of the named cards."""
    for name, (cost, types) in _CARDS.items():
        path = tmp_path / name[0].lower() / f"{name.lower()}.txt"
        path.parent.mkdir(exist_ok=True)
        cost_line = f"mana cost: {cost}\n" if cost else ""
        path.write_text(f"name: {name.lower()}\n{cost_line}types: {types}\n", encoding="utf-8")

    def lines(*names: str) -> list[str]:
        deck = GeneratedDeck(label="gen-1", set_code="TST", deck=Deck.of(names))
        analyze_decks([deck], tmp_path, no_rarity=True, source_summary=[("decks.txt", 1)])
        return capsys.readouterr().out.splitlines()

    return lines


def _section(lines: list[str], title: str) -> list[str]:
    """The lines under ``=== title``, up to the next blank one."""
    start = next(i for i, line in enumerate(lines) if line.startswith(f"=== {title}"))
    return lines[start + 1 : lines.index("", start)]


def _words(line: str) -> list[str]:
    return line.replace(":", " ").split()


def test_a_deck_is_split_into_lands_colors_and_curve(report) -> None:
    lines = report("Forest", "Bear", "Bolt", "Tower")  # a basic and a nonbasic land

    assert [_words(line) for line in _section(lines, "Land breakdown")] == [
        ["basic", "1.00"], ["nonbasic", "1.00"], ["total", "2.00"],
    ]
    pips = {words[0]: words[1] for words in map(_words, _section(lines, "Pip distribution"))}
    assert pips == {"W": "1.00", "U": "0.00", "B": "0.00", "R": "1.00", "G": "1.00"}
    types = {words[0]: words[1] for words in map(_words, _section(lines, "Type balance")[1:])}
    assert (types["Land"], types["Creature"], types["Instant"]) == ("2.00", "1.00", "1.00")
    curve = _section(lines, "Mana curve")
    assert curve[0] == "  avg mana value: 1.50"
    assert _cards_per_bucket(curve) == {"1": 1, "2": 1}


def _cards_per_bucket(curve: list[str]) -> dict[str, int]:
    """The nonzero bars of the mana curve: mana value -> how many cards."""
    bars = {words[1]: int(words[2].split("/")[0]) for words in map(_words, curve[1:])}
    return {bucket: cards for bucket, cards in bars.items() if cards}


def test_a_card_without_a_converted_text_is_counted_not_crashing(report) -> None:
    lines = report("Mystery", "Plains")
    assert "  unresolved card names (skipped from stats): 1" in lines
    assert _words(_section(lines, "Land breakdown")[0]) == ["basic", "1.00"]


def test_seven_mana_and_more_share_the_last_bucket(report) -> None:
    curve = _section(report("Pebble", "Titan", "Colossus"), "Mana curve")
    assert _cards_per_bucket(curve) == {"0": 1, "7+": 2}


def test_distinct_nonbasic_count_excludes_basic_lands(report) -> None:
    lines = report("Bear", "Plains", "Plains", "Island", "Bolt")
    assert "  distinct nonbasic card names: 2" in lines


def test_sealed_subcommand_dispatches() -> None:
    args = build_parser().parse_args(
        ["analyze-generated-decks", "decks.txt", "--cards-path", "cards"],
    )
    assert args.func is handler("analyze-generated-decks")
    assert args.decks_files == [Path("decks.txt")]
    assert args.no_rarity is False
