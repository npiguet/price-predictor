"""``collect-altered-cards --round steered`` on a fixture catalogue and fixture
counts (FR-058c, FR-058d)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from effects.application import steered_altered_cards
from effects.application.collect_altered_cards import CollectAlteredCardsConfig, DeckDraw, decks_of
from effects.application.steered_altered_cards import (
    SteeredGeneration,
    SteeredRound,
    SteerOutcome,
    combined_counts,
    rule_carriers,
    script_index,
    steer,
)
from effects.domain.altered_card_rounds import AlteredCardGames, ShortPair, detected_rules
from effects.domain.card_printings import ExcludedCards
from effects.domain.coverage import DeckCandidate
from effects.domain.provenance import ProvenanceKey
from effects.domain.rule_catalogue import Polarity
from effects.infrastructure.rules_catalogue_io import load_heads, load_scenarios
from tests.unit.effects.file_builders import EDITIONS_FIXTURE

_SCRIPTS = {
    "s/servant_of_the_stinger.txt": [
        "Name:Servant of the Stinger", "ManaCost:1 B", "Types:Creature Human Warlock",
        "PT:1/3", "K:Deathtouch",
    ],
    "g/grizzly_bears.txt": ["Name:Grizzly Bears", "ManaCost:1 G", "Types:Creature Bear",
                            "PT:2/2"],
    "v/venom_slinger.txt": [
        "Name:Venom Slinger", "ManaCost:2 B", "Types:Creature Snake", "PT:1/1", "K:Deathtouch",
        "A:AB$ DealDamage | Cost$ T | ValidTgts$ Creature | NumDmg$ 1 | SpellDescription$ ping.",
    ],
    "h/held_card.txt": ["Name:Held Card", "ManaCost:B", "Types:Creature Rat", "PT:1/1",
                        "K:Deathtouch"],
    "t/two_faces.txt": ["Name:Front Face", "ManaCost:B", "Types:Creature Rat", "PT:1/1",
                        "K:Deathtouch", "ALTERNATE", "Name:Back Face", "Types:Creature Rat"],
}
_SLINGER_PING = ProvenanceKey("cardsfolder/v/venom_slinger.txt", 0, "spell", 1)
_SLINGER_TOUCH = ProvenanceKey("cardsfolder/v/venom_slinger.txt", 0, "keyword", 0)
_SCRIPT_TEXTS = {
    _SLINGER_PING: "AB$ DealDamage | Cost$ T | NumDmg$ 1 | SpellDescription$ ping. "
                   "| ValidTgts$ Creature",
    _SLINGER_TOUCH: "Deathtouch",
}


def _scenario(sid, rule, cards, variants):
    return {"id": sid, "rules": [rule], "record_kind": "combat", "cards": cards,
            "detector": {"family": "keyword_combat", "record_kind": "combat", "outcome": "o",
                         "near_miss": "n", "params": {"keyword": "deathtouch"}},
            "variants": [{"label": "base", "polarity": "fires", "delta": "", "expected": ""},
                         *variants]}


@pytest.fixture
def world(tmp_path):
    forge = tmp_path / "cardsfolder"
    for relative, lines in _SCRIPTS.items():
        (forge / relative).parent.mkdir(parents=True, exist_ok=True)
        (forge / relative).write_text("\n".join(lines) + "\n", encoding="utf-8")
    rules = tmp_path / "rules"
    (rules / "scenarios").mkdir(parents=True)
    (rules / "heads").mkdir()
    scenario = _scenario("702.2b-1", "702.2b",
                         ["Servant of the Stinger", "Grizzly Bears", "Held Card", "Front Face"], [
        {"label": "no_touch", "polarity": "does_not_fire", "delta": "d", "expected": "",
         "operation": "keyword", "script_edit": {
             "card": "Servant of the Stinger", "remove": ["K:Deathtouch"], "add": []}},
        {"label": "bear_touch", "polarity": "fires", "delta": "d", "expected": "",
         "operation": "keyword", "script_edit": {
             "card": "Grizzly Bears", "remove": [], "add": ["K:Deathtouch"]}},
        {"label": "held", "polarity": "does_not_fire", "delta": "d", "expected": "",
         "operation": "keyword", "script_edit": {
             "card": "Held Card", "remove": ["K:Deathtouch"], "add": []}},
    ])
    (rules / "scenarios" / "702.2.json").write_text(
        json.dumps({"unit": "702.2", "scenarios": [scenario]}), encoding="utf-8")
    (rules / "heads" / "702.2.jsonl").write_text(
        json.dumps({"id": "702.2b", "output": "trained", "outputs": ["zone_outcome"]}) + "\n",
        encoding="utf-8")
    counts = {"generation": "gen-3", "rules": {
        "702.2b": {"fires": {"forge_ai": 150}, "does_not_fire": {"forge_ai": 10}}},
        "carriers": {"702.2b": [
            {"script_file": "cardsfolder/v/venom_slinger.txt", "records": 9, "lines": [
                {"key": _SLINGER_PING.sidecar_dict(), "records": 9},
                {"key": _SLINGER_TOUCH.sidecar_dict(), "records": 9}]},
            {"script_file": "tokenscripts/b_1_1_rat_deathtouch.txt", "records": 3, "lines": []},
        ]}}
    catalogue = load_scenarios(rules)
    generation = SteeredGeneration(
        catalogue=catalogue, index=script_index(sorted(forge.rglob("*.txt"))),
        forge_cards_path=forge, held_out=frozenset({"held card"}),
        script_text_of=_SCRIPT_TEXTS.get, output_path=tmp_path / "altered-card-scripts",
        rng=random.Random(3),
    )
    return generation, counts, rules


_SHORT = ShortPair("702.2b", Polarity.DOES_NOT_FIRE, 10, 90)


def test_a_rule_s_carriers_are_its_scenario_cards_and_its_counted_cards(world):
    generation, counts, _ = world
    carriers = rule_carriers("702.2b", counts, generation.sources)
    assert set(carriers) == {"Servant of the Stinger", "Grizzly Bears", "Venom Slinger"}
    assert carriers["Venom Slinger"].keys == {_SLINGER_PING, _SLINGER_TOUCH}


def test_an_excluded_card_carries_nothing(world):
    """A card no sealed pool deals (``card_printings``) yields no altered card,
    named by a scenario or counted alike."""
    generation, counts, _ = world
    generation.excluded = ExcludedCards(frozenset({"venom slinger", "grizzly bears"}))
    carriers = rule_carriers("702.2b", counts, generation.sources)
    assert set(carriers) == {"Servant of the Stinger"}


def test_a_carrier_takes_its_pair_s_script_edits_then_near_misses(world):
    generation, counts, _ = world
    made = generation.altered_cards([_SHORT], counts, total=5)

    assert [v.perturbation for v in made][0] == "script_edit 702.2b-1/no_touch"
    servant = made[0]
    assert "K:Deathtouch" not in servant.path.read_text(encoding="utf-8").splitlines()
    assert servant.name.startswith("Servant of the Stinger Altered ")
    assert {v.rule for v in made} == {"702.2b"}
    near = made[1:]
    assert near and all(v.source_card == "Venom Slinger" for v in near)
    assert all(v.perturbation.startswith("near miss: ") for v in near)
    for altered_card in near:
        lines = altered_card.path.read_text(encoding="utf-8").splitlines()
        assert lines[-1] != _SCRIPTS["v/venom_slinger.txt"][-1]
        assert lines[1:-1] == _SCRIPTS["v/venom_slinger.txt"][1:-1]


def test_a_pair_s_edits_are_those_of_its_own_polarity(world):
    generation, counts, _ = world
    fires = ShortPair("702.2b", Polarity.FIRES, 0, 100)
    carriers = rule_carriers("702.2b", counts, generation.sources)
    made = generation.pair_altered_cards(fires, carriers, 1)
    assert [v.perturbation for v in made] == ["script_edit 702.2b-1/bear_touch"]


def test_no_altered_card_comes_from_a_held_out_or_multi_faced_card(world):
    generation, counts, _ = world
    made = generation.altered_cards([_SHORT], counts, total=50)
    assert not {v.source_card for v in made} & {"Held Card", "Front Face"}


def test_a_carrier_and_edit_yield_one_altered_card_in_the_whole_round(world):
    generation, counts, _ = world
    first = generation.altered_cards([_SHORT], counts, total=5)
    second = generation.altered_cards([_SHORT], counts, total=5)
    assert not {v.name for v in first} & {v.name for v in second}
    assert "script_edit 702.2b-1/no_touch" not in {v.perturbation for v in second}


def test_a_pair_takes_no_more_than_its_share(world):
    generation, counts, _ = world
    assert len(generation.altered_cards([_SHORT], counts, total=2)) == 2


def test_a_steered_deck_holds_one_rule_s_altered_cards_and_names_it():
    units = {
        "a1": AlteredCardGames("a1", "altered-card-scripts/a1.txt", rule="702.2b"),
        "a2": AlteredCardGames("a2", "altered-card-scripts/a2.txt", rule="702.2b"),
        "b1": AlteredCardGames("b1", "altered-card-scripts/b1.txt", rule="704.5f"),
    }
    candidates = {name: DeckCandidate(name, "{B}") for name in units}
    decks, rules = decks_of({"a1": 1.0, "a2": 2.0, "b1": 1.0}, units,
                            DeckDraw(candidates, 30, random.Random(1)), by_rule=True)
    assert len(decks) == len(rules) == 30
    assert set(rules) == {"702.2b", "704.5f"}
    for deck, rule in zip(decks, rules, strict=True):
        assert {units[c].rule for c in deck if c in units} == {rule}


def test_the_corpus_counts_and_the_run_s_counts_add_up():
    total = combined_counts(
        {"rules": {"a": {"fires": {"forge_ai": 2}}}},
        {"rules": {"a": {"fires": {"forge_ai": 1, "aimed": 4}}, "b": {"fires": {"aimed": 1}}}},
    )
    assert total == {"rules": {"a": {"fires": {"forge_ai": 3, "aimed": 4}},
                               "b": {"fires": {"aimed": 1}}}}


class _Ruled:
    """The run's rule counts, one document per recount: the n-th ``update``
    makes the n-th document current."""

    def __init__(self, *documents, damaged=()):
        self._documents = [{"rules": {}}, *documents]
        self._at = 0
        self.damaged = list(damaged)

    def update(self):
        self._at = min(self._at + 1, len(self._documents) - 1)

    def document(self):
        return self._documents[self._at]


def test_a_damaged_shard_the_recount_met_goes_to_the_run_manifest(world, monkeypatch):
    """Counted up to the damage and named in ``run.json``: one damaged shard
    must not stop the round."""
    gaining = [{"rules": {}}]
    supervisor = MagicMock()
    _steer(world, monkeypatch, _Ruled(*gaining, damaged=["s.jsonl.gz: corrupt"]),
           _Round(steer_iterations=1, supervisor=supervisor))
    supervisor.record.assert_any_call(corrupt_shards=["s.jsonl.gz: corrupt"])


@dataclass(frozen=True)
class _Round:
    """What a test sets of its steered round: how many iterations it may take
    (``CollectAlteredCardsConfig``'s default when None) and the supervisor it
    reports to (a fresh mock when None)."""

    steer_iterations: int | None = None
    supervisor: MagicMock | None = None


def _steer(world, monkeypatch, ruled, round_: _Round = _Round()):
    generation, counts, rules = world
    supervisor = round_.supervisor
    iterations = {} if round_.steer_iterations is None else {
        "steer_iterations": round_.steer_iterations}
    played = []

    def play(rounds, supervisor, *, rng):
        played.append((dict(rounds.units), rounds.by_rule))
        return False

    monkeypatch.setattr(steered_altered_cards, "play_altered_card_rounds", play)
    monkeypatch.setattr(steered_altered_cards, "prepare_altered_cards",
                        lambda config, altered_cards: altered_cards)
    config = CollectAlteredCardsConfig(
        steer_altered_cards=3, rules_dir=rules, effect_records=rules.parent / "records",
        altered_card_scripts=rules.parent / "altered-card-scripts", **iterations,
    )
    catalogue = load_scenarios(rules)
    units: dict = {}
    result = steer(SteeredRound(
        config=config, generation=generation, counts=counts,
        heads=load_heads(rules, catalogue.rules()), detected=detected_rules(catalogue),
        units=units, supervisor=supervisor or MagicMock(), games=MagicMock(), ruled=ruled,
    ))
    return result, played, units


def test_a_rule_whose_short_polarity_gained_nothing_retires(world, monkeypatch):
    played_any, played, _ = _steer(world, monkeypatch, _Ruled())
    assert played_any is SteerOutcome.PLAYED and len(played) == 1
    units, by_rule = played[0]
    assert by_rule and {unit.rule for unit in units.values()} == {"702.2b"}


def test_a_rule_that_gained_plays_again_with_new_altered_cards_until_the_last_iteration(
    world, monkeypatch,
):
    gaining = [{"rules": {"702.2b": {"does_not_fire": {"aimed": n}}}} for n in (5, 10, 15)]
    _, played, units = _steer(world, monkeypatch, _Ruled(*gaining), _Round(steer_iterations=3))
    assert len(played) == 3
    names = [set(round_units) for round_units, _ in played]
    assert not (names[0] & names[1]) and not (names[1] & names[2])
    assert set(units) == names[0] | names[1] | names[2]


def test_the_round_ends_when_no_short_pair_is_left(world, monkeypatch):
    filled = {"rules": {"702.2b": {"does_not_fire": {"aimed": 90}}}}
    _, played, _ = _steer(world, monkeypatch, _Ruled(filled), _Round(steer_iterations=5))
    assert len(played) == 1


def test_a_corpus_with_no_short_pair_plays_nothing(world, monkeypatch):
    generation, counts, _ = world
    counts["rules"]["702.2b"]["does_not_fire"]["forge_ai"] = 500
    played_any, played, _ = _steer(world, monkeypatch, _Ruled())
    assert played_any is SteerOutcome.NOTHING_SHORT and played == []


def test_the_script_index_finds_every_face_s_name(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("Name:Front\nALTERNATE\nName:Back\n", encoding="utf-8")
    assert script_index([path]) == {"Front": path, "Back": path}


def test_collect_steered_unstages_however_it_ends(world, monkeypatch, tmp_path, fake_supervisor):
    """FR-058b: the round's staged altered cards leave Forge's custom-cards directory."""
    from effects.application import collect_altered_cards

    _, counts, rules = world
    counts_path = tmp_path / "counts.json"
    counts_path.write_text(json.dumps(counts), encoding="utf-8")
    unstage = MagicMock(return_value=0)
    monkeypatch.setattr(steered_altered_cards, "unstage_altered_cards", unstage)
    monkeypatch.setattr(steered_altered_cards, "steer", MagicMock(side_effect=RuntimeError("boom")))
    forge = tmp_path / "cardsfolder"
    config = CollectAlteredCardsConfig(
        round=collect_altered_cards.AlteredCardRound.STEERED, rule_counts=counts_path,
        rules_dir=rules,
        forge_cards_path=forge, forge_editions_path=EDITIONS_FIXTURE,
        effect_records=tmp_path / "records",
        altered_card_scripts=tmp_path / "altered-card-scripts", cards_folders=(tmp_path / "none",),
    )
    with pytest.raises(RuntimeError):
        collect_altered_cards.run(config)
    unstage.assert_called_once_with()


def test_the_steered_round_is_what_round_steered_runs(monkeypatch, tmp_path):
    from effects.application import collect_altered_cards

    collect = MagicMock(return_value=0)
    monkeypatch.setattr(steered_altered_cards, "collect_steered", collect)
    (tmp_path / "cards").mkdir()
    config = CollectAlteredCardsConfig(
        round=collect_altered_cards.AlteredCardRound.STEERED, forge_cards_path=tmp_path / "cards",
        effect_records=tmp_path / "records", altered_card_scripts=tmp_path / "altered-card-scripts",
    )
    assert collect_altered_cards.run(config) == 0
    collect.assert_called_once()



def test_the_steered_rule_count_says_how_many_cut_games_it_left_out(tmp_path, caplog):
    """The run's own shards are counted as rule-counts counts them, cut
    games left out, and the count says so in rule-counts' words."""
    import logging
    from pathlib import Path

    from effects.application.steered_altered_cards import RuleCountSetup, RunRuleCounter
    from tests.unit.effects.builders import (
        GEN3_FIXTURE_GAMES,
        GEN3_SIDECAR_FOLDERS,
        write_cut_gen3_fixture,
    )

    records = tmp_path / "records"
    # The fixture without its markers: every game in it reads as cut.
    write_cut_gen3_fixture(records / "run-1.0-a.jsonl.gz")
    counter = RunRuleCounter(records, "run-1", RuleCountSetup(
        rules_dir=Path(__file__).parents[4] / "rules",
        sidecar_roots={"cardsfolder": GEN3_SIDECAR_FOLDERS[0],
                       "tokenscripts": GEN3_SIDECAR_FOLDERS[1]},
        workers=1))

    with caplog.at_level(logging.INFO):
        counter.update()

    assert counter.total.cut_games == GEN3_FIXTURE_GAMES and counter.total.records == 0
    assert (f"{GEN3_FIXTURE_GAMES} gen-3 game(s) without a game-end marker (cut) left out "
            "of every count" in caplog.text)
