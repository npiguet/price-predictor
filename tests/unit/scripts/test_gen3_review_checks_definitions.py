"""Each review check counts only what its finding meant: the legitimate cases of the
review pilot's residual counts are not flagged.

Records come from the gen-3 fixture where one carries the case (a combat with a lethal
creature, a mana record, a game-end record shaped from it); the Equipment and counterspell
scripts are written here, since the fixture's sidecars hold neither.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import pytest
from gen3_review_checks_parts.counter_checks import CounterHalves
from gen3_review_checks_parts.forced_checks import ForcedHalves
from gen3_review_checks_parts.game_checks import LethalCombat, RescueRecords, lethal_creatures
from gen3_review_checks_parts.half_checks import EquipHalves
from gen3_review_checks_parts.sidecars import Sidecars

RECORDS = Path(__file__).resolve().parents[2] / "fixtures" / "effects" / "gen3-records.jsonl.gz"
GAME_ENDING_COMBAT = "lethal-creatures-without-death[game-ending-combat]"


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    with gzip.open(RECORDS, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _event_types(record: dict) -> list[str]:
    return [event["type"] for event in record["payload"].get("events") or []]


def _mana_record(rows: list[dict]) -> dict:
    """The fixture's first natural mana ability's half: a tap and the mana it made."""
    return next(r for r in rows if r["kind"] == "resolution" and not r["fork"]
                and _event_types(r) == ["tapped", "mana_produced"])


def _lethal_combat(rows: list[dict]) -> dict:
    """The fixture's first natural combat a player lost the game in."""
    return next(r for r in rows if r["kind"] == "combat" and not r["fork"]
                and "player_lost" in _event_types(r))


def _lethal_creature(record: dict) -> str:
    """The one creature of ``record`` whose damage is lethal."""
    (creature,) = lethal_creatures(record)
    return creature


def _event(rows: list[dict], kind: str, *subjects: str) -> dict:
    """An event of ``kind``, shaped from the fixture's first mana event."""
    event = copy.deepcopy(_mana_record(rows)["payload"]["events"][0])
    event.update(type=kind, subjects=list(subjects))
    return event


def _tally(check, *records: dict) -> dict[str, tuple[int, int]]:
    for record in records:
        check.feed(record)
    return {line.name: (line.count, line.total) for line in check.lines()}


# ── lethal creatures ─────────────────────────────────────────────────────


def test_a_lethal_creature_that_stayed_in_play_is_counted(rows):
    assert _tally(LethalCombat(), _lethal_combat(rows))[GAME_ENDING_COMBAT] == (1, 1)


def test_a_regenerated_lethal_creature_is_not_counted(rows):
    record = copy.deepcopy(_lethal_combat(rows))
    record["payload"]["events"].append(_event(rows, "regenerated", _lethal_creature(record)))
    assert _tally(LethalCombat(), record)[GAME_ENDING_COMBAT] == (0, 0)


def test_an_indestructible_lethal_creature_is_not_counted(rows):
    record = copy.deepcopy(_lethal_combat(rows))
    lethal = _lethal_creature(record)
    creature = next(e for e in record["state"]["entities"] if e["id"] == lethal)
    creature["lines"] = [{"keys": [], "kind": "keyword", "granted": False,
                          "fragment": "Indestructible"}]
    assert _tally(LethalCombat(), record)[GAME_ENDING_COMBAT] == (0, 0)


# ── rescue records ───────────────────────────────────────────────────────


def _game_end_record(rows: list[dict], *events: str) -> dict:
    """A game-end record shaped from the fixture's mana record: no key, no cost half."""
    record = copy.deepcopy(_mana_record(rows))
    record["ability"] = []
    record["payload"]["events"] = [_event(rows, kind) for kind in events]
    return record


def test_a_mana_record_that_made_no_mana_is_no_rescue_record(rows):
    """A mana ability that tapped for nothing keeps its key, so it is not the game's end."""
    record = copy.deepcopy(_mana_record(rows))
    record["payload"]["events"] = [_event(rows, "tapped")]
    assert _tally(RescueRecords(), record)[
        "rescue-records-holding-more-than-the-outcome"] == (0, 0)


def test_a_game_end_record_holding_only_the_outcome_is_counted_clean(rows):
    record = _game_end_record(rows, "player_lost")
    assert _tally(RescueRecords(), record)[
        "rescue-records-holding-more-than-the-outcome"] == (0, 1)


def test_a_game_end_record_holding_more_is_flagged(rows):
    record = _game_end_record(rows, "player_lost", "tapped")
    assert _tally(RescueRecords(), record)[
        "rescue-records-holding-more-than-the-outcome"] == (1, 1)


# ── forced halves stamped before the turn action ─────────────────────────


def _forced(rows: list[dict], phase: str, turn: int, *, combatant: bool) -> dict:
    record = copy.deepcopy(_lethal_combat(rows))
    record.update(fork=True, interventional=True, link_id=None, kind="resolution",
                  moment="resolution", directed=False, ability=[{
                      "script_file": "cardsfolder/s/shock.txt", "face": 0,
                      "trait_kind": "spell", "index_within_kind": 0}])
    record["payload"] = {"outcome": "resolved", "events": []}
    glob = record["state"]["global"]
    glob.update(phase=phase, turn=turn)
    for entity in record["state"]["entities"]:
        entity["combat"] = entity["combat"] if combatant else None
    return record


def _natural(rows: list[dict], phase: str, turn: int) -> dict:
    record = copy.deepcopy(_lethal_combat(rows))
    record["state"]["global"].update(phase=phase, turn=turn)
    return record


def test_a_combat_half_of_a_turn_with_no_attacker_is_not_early(rows):
    forced = _forced(rows, "combat_declare_attackers", 7, combatant=False)
    result = _tally(ForcedHalves(), forced)
    assert result["forced-halves-stamped-before-turn-action"] == (0, 1)


def test_a_combat_half_with_a_live_combatant_at_that_step_is_early(rows):
    forced = _forced(rows, "combat_end", 7, combatant=False)
    live = _natural(rows, "combat_end", 7)
    result = _tally(ForcedHalves(), live, forced)
    assert result["forced-halves-stamped-before-turn-action"] == (1, 1)


# ── Equipment and counterspells, from scripts written here ───────────────


def _write_card(root: Path, name: str, lines: list[tuple[str, str]]) -> str:
    """A converted card ``name`` whose sidecar holds ``(line_kind, script_text)`` lines,
    each declaring the key of its position; the script file."""
    script = f"cardsfolder/{name[0]}/{name}.txt"
    folder = root / "cardsfolder" / name[0]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text("name: x\n", encoding="utf-8")
    sidecar = {"card": name, "script_file": script, "dropped_keys": [], "lines": [{
        "line_index": index, "line_kind": kind, "prose_offset": 0, "sub_ability_links": [],
        "script_api_type": None, "script_param_keys": [], "script_text": text,
        "role_spans": [], "provenance": [{
            "script_file": script, "face": 0, "trait_kind": kind, "index_within_kind": 0}],
    } for index, (kind, text) in enumerate(lines)]}
    (folder / f"{name}.provenance.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return script


def _key(script: str, kind: str) -> dict:
    return {"script_file": script, "face": 0, "trait_kind": kind, "index_within_kind": 0}


def _equip_half(rows: list[dict], script: str, *events: str) -> dict:
    record = copy.deepcopy(_mana_record(rows))
    record["ability"] = [_key(script, "keyword")]
    record["payload"]["events"] = [_event(rows, kind) for kind in events]
    return record


def test_equipment_that_gives_a_trait_unconditionally_is_flagged_without_a_change(
    rows, tmp_path,
):
    script = _write_card(tmp_path, "bonesplitter", [(
        "static", "AddPower$ 2 | Affected$ Creature.EquippedBy | Mode$ Continuous")])
    result = _tally(EquipHalves(Sidecars(tmp_path)), _equip_half(rows, script, "attached"))
    assert result["equip-halves-without-stat-change"] == (1, 1)


@pytest.mark.parametrize(("name", "lines"), [
    ("armory_of_iroas", [("trigger", "Mode$ Attacks | ValidCard$ Card.EquippedBy")]),
    ("brass_knuckles", [("static", "AddKeyword$ Double Strike | Affected$ Creature.EquippedBy "
                                   "| IsPresent$ Equipment.AttachedTo Creature.EquippedBy "
                                   "| Mode$ Continuous")]),
])
def test_equipment_that_changes_nothing_on_attaching_is_not_counted(rows, tmp_path, name, lines):
    script = _write_card(tmp_path, name, lines)
    result = _tally(EquipHalves(Sidecars(tmp_path)), _equip_half(rows, script, "attached"))
    assert result["equip-halves-without-stat-change"] == (0, 0)


def _counter_half(rows: list[dict], script: str, kind: str, *events: str) -> dict:
    record = copy.deepcopy(_mana_record(rows))
    record.update(random_player=True, ability=[_key(script, kind)])
    record["payload"]["events"] = [_event(rows, e) for e in events]
    return record


_COUNTERSPELL = "SP$ Counter | TargetType$ Spell"
_NOT_A_COUNTER = "AB$ Pump | Cost$ T | NumAtt$ 1"


def test_a_creature_whose_other_line_is_a_counterspell_is_not_selected(rows, tmp_path):
    script = _write_card(tmp_path, "azorius_guildmage", [
        ("ability", _NOT_A_COUNTER), ("spell", _COUNTERSPELL)])
    half = _counter_half(rows, script, "ability")
    assert not _tally(CounterHalves(Sidecars(tmp_path)), half)[
        "counter-halves-random-player-not-countered[spell-target]"][1]


def test_an_acting_counterspell_line_that_countered_nothing_is_flagged(rows, tmp_path):
    script = _write_card(tmp_path, "cancel", [("spell", _COUNTERSPELL)])
    half = _counter_half(rows, script, "spell")
    assert _tally(CounterHalves(Sidecars(tmp_path)), half)[
        "counter-halves-random-player-not-countered[spell-target]"] == (1, 1)


def test_a_counter_unless_its_controller_pays_is_not_flagged_for_the_payment(rows, tmp_path):
    script = _write_card(tmp_path, "jwari_disruption", [(
        "spell", "SP$ Counter | TargetType$ Spell | UnlessCost$ 1")])
    half = _counter_half(rows, script, "spell")
    assert _tally(CounterHalves(Sidecars(tmp_path)), half)[
        "counter-halves-random-player-not-countered[spell-target]"] == (0, 0)
