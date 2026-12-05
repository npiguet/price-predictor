"""The rules ``collect-altered-cards`` plays its two rounds by (root spec § 8.15).

What an altered card's games are, when an altered card is done, and, for the steered
round, which (rule, polarity) pairs are short, how the round's altered cards are
split over them, which script lines a rule's tags act through and when a rule
retires. The orchestration that writes scripts, reads shards and drives Forge
is ``application/collect_altered_cards.py``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from effects.domain.corpus_types import RuleCell
from effects.domain.coverage import CoverageUnit
from effects.domain.directed_polarities import DirectedForkGames
from effects.domain.provenance import ProvenanceKey, SourceTree
from effects.domain.records import EffectRecord, acting_keys
from effects.domain.rule_catalogue import (
    MapVerdict,
    Polarity,
    RuleMapEntry,
    ScenarioCatalogue,
)
from effects.domain.script_text import (
    CHOOSER_APIS,
    RELABELLED_KEYS,
    api_of,
    params,
    segments,
)


class AlteredCardRound(StrEnum):
    """Which altered-card round ``collect-altered-cards --round`` runs (FR-058a, FR-058c)."""

    UNTARGETED = "untargeted"
    STEERED = "steered"


DEFAULT_ALTERED_CARD_GAMES = 2
DEFAULT_NO_PROGRESS_ROUNDS = 3
DEFAULT_STEER_FLOOR = 100
DEFAULT_STEER_ALTERED_CARDS = 2000
DEFAULT_STEER_MIN_GAIN = 1
DEFAULT_STEER_ITERATIONS = 5

#: The polarities a steered round fills; ``other`` is a third branch no
#: floor applies to.
STEERED_POLARITIES: tuple[Polarity, ...] = (Polarity.FIRES, Polarity.DOES_NOT_FIRE)


def altered_card_script_file(file_name: str) -> str:
    """The provenance ``script_file`` an altered card's records name it by: its file
    in the flat altered-card tree."""
    return f"{SourceTree.ALTERED_CARD_SCRIPTS}/{file_name}"


@dataclass
class AlteredCardGames(CoverageUnit):
    """One altered card's progress toward ``--altered-card-games`` games (FR-058a).

    ``rule`` is the rule a steered altered card is aimed at, None in the
    untargeted round.
    """

    name: str
    script_file: str
    rule: str | None = None
    games: set[str] = field(default_factory=set)
    retired: bool = False
    rounds_without_progress: int = 0
    rounds_unseen: int = 0

    @property
    def progress(self) -> int:
        """Distinct games."""
        return len(self.games)


@dataclass
class AlteredCardShardGames:
    """What one shard says of the altered cards: per altered-card script file the games
    holding a record that acts through it, the altered-card files any snapshot
    showed, and the records read."""

    games: dict[str, set[str]] = field(default_factory=dict)
    seen: set[str] = field(default_factory=set)
    records: int = 0
    #: What ended a shard's read early (a damaged member or line), each its
    #: read's message; the records before the damage are counted.
    damaged: list[str] = field(default_factory=list)
    #: Gen-3 games without a game-end marker, left out of ``games``.
    cut_games: int = 0
    #: The directed forks the shard's records show, by rule and altered card.
    directed: DirectedForkGames = field(default_factory=DirectedForkGames)

    def add(self, record: EffectRecord) -> None:
        """Count one record: its acting key, or its decision candidate's key,
        names the altered card's file (FR-058a); every entity's lines name the
        altered cards it shows."""
        self.records += 1
        self.directed.add(record)
        for key in acting_keys(record):
            if key.tree == SourceTree.ALTERED_CARD_SCRIPTS:
                self.games.setdefault(key.script_file, set()).add(record.game_id)
        for entity in record.state.entities:
            self.seen.update(
                key.script_file for key in entity.line_keys
                if key.tree == SourceTree.ALTERED_CARD_SCRIPTS
            )

    def merge(self, other: AlteredCardShardGames) -> None:
        for script_file, games in other.games.items():
            self.games.setdefault(script_file, set()).update(games)
        self.seen |= other.seen
        self.records += other.records
        self.damaged += other.damaged
        self.cut_games += other.cut_games
        self.directed.merge(other.directed)

    def drop_games(self, cut: frozenset[str]) -> None:
        """Leave the cut games out of every altered card's games: build-corpus
        drops a game its shard holds no game-end marker for. What their
        snapshots showed stays shown."""
        for games in self.games.values():
            games -= cut
        self.games = {script: games for script, games in self.games.items() if games}
        self.directed.drop_games(cut)
        self.cut_games += len(cut)


def credit_games(
    units: Mapping[str, AlteredCardGames], found: AlteredCardShardGames,
) -> set[str]:
    """Add ``found``'s games to the units; returns the names of the units its
    snapshots showed."""
    shown: set[str] = set()
    for name, unit in units.items():
        unit.games |= found.games.get(unit.script_file, set())
        if unit.script_file in found.seen or unit.script_file in found.games:
            shown.add(name)
    return shown


def missing_games(units: Mapping[str, AlteredCardGames], target: int) -> dict[str, float]:
    """Each unfinished altered card's deck weight: the games it still lacks."""
    return {
        name: float(unit.shortfall(target))
        for name, unit in units.items() if not unit.done(target)
    }


# ── the steered round ──────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ShortPair:
    """A (rule, polarity) with fewer than ``--steer-floor`` records over every
    source (FR-058c)."""

    rule: str
    polarity: Polarity
    records: int
    shortfall: int


def pair_records(counts: Mapping, rule: str, polarity: Polarity) -> int:
    """A (rule, polarity)'s records over every source in a ``rule-counts``
    document's ``rules`` section, ``fork`` included by decision (a combat
    counts once per probe toward ``--steer-floor``); zero for a rule it
    omits."""
    by_polarity = counts.get("rules", {}).get(rule, {})
    return sum(by_polarity.get(str(polarity), {}).values())


def detected_rules(catalogue: ScenarioCatalogue) -> frozenset[str]:
    """The rules some scenario declares a detector for that can tag a record:
    not ``none``, not ``same_as`` another scenario, and asking no record kind
    for an event it never lists (``DetectorIndex.untaggable``), since no
    altered card could fill such a rule's counts."""
    from effects.domain.rule_detectors import DetectorIndex

    return DetectorIndex.of(catalogue).declared_rules


@dataclass(frozen=True, slots=True)
class SteerScope:
    """The rules a steered round may chase: the rule map's heads, the rules
    with a declared detector, the pair floor, and the rules already retired."""

    heads: Mapping[str, RuleMapEntry]
    detected: frozenset[str]
    floor: int
    retired: frozenset[str] = frozenset()

    def steerable_rules(self) -> Iterator[str]:
        """The detected, unretired rules the map marks ``trained``, in rule
        order."""
        for rule in sorted(self.detected - self.retired):
            entry = self.heads.get(rule)
            if entry is not None and entry.verdict is MapVerdict.TRAINED:
                yield rule


def short_pairs(counts: Mapping, scope: SteerScope) -> list[ShortPair]:
    """Every short pair of a rule the map marks ``trained`` with a declared
    detector, not retired, in rule order; a rule the counts omit is short in
    both polarities."""
    found: list[ShortPair] = []
    for rule in scope.steerable_rules():
        for polarity in STEERED_POLARITIES:
            records = pair_records(counts, rule, polarity)
            if records < scope.floor:
                found.append(
                    ShortPair(rule, polarity, records, scope.floor - records),
                )
    return found


def altered_card_shares(pairs: list[ShortPair], total: int) -> dict[RuleCell, int]:
    """``--steer-altered-cards`` split over the pairs by shortfall, at least one
    each (FR-058c): ``total × shortfall ÷ summed shortfall``, rounded down."""
    summed = sum(pair.shortfall for pair in pairs)
    return {
        (pair.rule, pair.polarity): max(1, math.floor(total * pair.shortfall / summed))
        for pair in pairs
    }


def gained(
    before: Mapping, after: Mapping, pairs: Iterable[ShortPair],
) -> dict[str, int]:
    """Per rule, the most records any of its short polarities gained from
    ``before`` to ``after``."""
    best: dict[str, int] = {}
    for pair in pairs:
        gain = (pair_records(after, pair.rule, pair.polarity)
                - pair_records(before, pair.rule, pair.polarity))
        best[pair.rule] = max(best.get(pair.rule, gain), gain)
    return best


def rules_to_retire(gains: Mapping[str, int], *, min_gain: int) -> set[str]:
    """The rules whose short polarities gained fewer than ``--steer-min-gain``
    records this iteration (FR-058d)."""
    return {rule for rule, gain in gains.items() if gain < min_gain}


#: Line-kind prefixes of a Forge source script whose rest is one trait.
_TRAIT_PREFIXES: tuple[str, ...] = ("A:", "T:", "S:", "R:", "K:")


def _trait_body(line: str) -> str | None:
    """A source line's trait text without its kind prefix (``SVar:Name:``
    included); None for any other line."""
    stripped = line.strip()
    if stripped.startswith("SVar:"):
        name_and_body = stripped[len("SVar:"):]
        _, separator, body = name_and_body.partition(":")
        return body if separator else None
    for prefix in _TRAIT_PREFIXES:
        if stripped.startswith(prefix):
            return stripped[len(prefix):]
    return None


def _elided_value(key: str, value: str, api: str | None) -> str:
    """A parameter's value as a source line and a sidecar compare it: the
    labels the converter renames elided, everything else whitespace-normalised."""
    if key in RELABELLED_KEYS:
        return "*"
    if key == "Choices" and api in CHOOSER_APIS:
        return "*"
    if key == "ResultSubAbilities":
        return ",".join(f"{item.partition(':')[0]}:*" for item in value.split(","))
    return " ".join(value.split())


def _signature(segment: str) -> tuple:
    """A segment's parameters, each renamed label's value elided, so a source
    line and the sidecar's relabelled chain compare equal; a bare keyword is
    its own text."""
    found = params(segment)
    if not found:
        return ("keyword", segment.strip())
    api = api_of(found)
    return tuple(sorted(
        (key, _elided_value(key, value, api)) for key, value in found.items()
    ))


def acting_lines(source_lines: list[str], script_text: str) -> list[int]:
    """The indices of the source script lines that make up a sidecar line's
    chained ``script_text``: each trait or SVar line whose parameters equal
    one of its segments'."""
    wanted = {_signature(segment) for segment in segments(script_text)}
    return [
        index for index, line in enumerate(source_lines)
        if (body := _trait_body(line)) is not None and _signature(body) in wanted
    ]


@dataclass(frozen=True, slots=True)
class CarrierLines:
    """One carrier of a rule from the counts: a card's script file and the
    keys of the lines the rule's tags act through on it."""

    script_file: str
    keys: tuple[ProvenanceKey, ...] = ()


def counted_carriers(counts: Mapping, rule: str) -> list[CarrierLines]:
    """A rule's carriers as ``rule-counts`` lists them, most records first."""
    found: list[CarrierLines] = []
    for carrier in counts.get("carriers", {}).get(rule, ()):
        script_file = carrier["script_file"]
        found.append(CarrierLines(script_file, tuple(
            ProvenanceKey.from_dict(line["key"], script_file=script_file)
            for line in carrier.get("lines", ())
        )))
    return found
