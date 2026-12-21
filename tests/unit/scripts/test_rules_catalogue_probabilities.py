"""``rules_catalogue.py directed-rules``' probabilities file: each listed rule's
records per registered polarity, from the counts the list was decided from, which
`match-outcomes` computes each rule's directed-fork probability from."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import rules_catalogue as rc
from rules_catalogue_parts import directed_forks as forks
from rules_catalogue_parts import reading

from tests.unit.effects.file_builders import EDITIONS_FIXTURE, FORGE_CARDS_FIXTURE

#: The committed catalogue.
RULES = Path(__file__).resolve().parents[3] / "rules"


def _row(counts, polarities=("fires", "does_not_fire")):
    return forks.DirectedRule(counts=counts, natural=counts, lacking=set(), variants=[],
                              by_counts=True, polarities=frozenset(polarities))


def test_each_rule_gets_the_records_of_its_registered_polarities():
    chosen = {
        "121.2": _row((0, 94402)),
        "702.9a": _row((40, 7000)),
    }
    assert forks.directed_polarity_records(chosen) == {
        "121.2": {"fires": 0, "does_not_fire": 94402},
        "702.9a": {"fires": 40, "does_not_fire": 7000},
    }


def test_a_rule_the_counts_cannot_speak_for_starts_with_no_record_on_its_polarities():
    assert forks.directed_polarity_records({"500.6": _row(None, polarities=("fires",))}) == {
        "500.6": {"fires": 0}}


def test_a_rule_is_judged_on_the_polarities_its_registered_scenario_variants_have():
    """704.5b registers only a fires variant: its does_not_fire polarity, empty for
    ever, is not written, so it reaches 0 once fires is full."""
    chosen = {
        "704.5b": _row((100, 0), polarities=("fires",)),
        "702.118b": _row((0, 30), polarities=("does_not_fire",)),
    }
    assert forks.directed_polarity_records(chosen) == {
        "704.5b": {"fires": 100}, "702.118b": {"does_not_fire": 30}}


def test_a_rule_whose_registered_scenario_variants_are_all_other_is_left_to_the_run_default():
    """111.10p and 205.1a register only an `other` variant: no polarity to fill, so the
    file names no rule and the run's --directed-fork-probability applies, as
    `collect-altered-cards` does."""
    assert forks.directed_polarity_records({"205.1a": _row((0, 0), polarities=())}) == {}


def test_the_document_carries_the_count_per_polarity():
    document = forks.probabilities_document({"704.5b": _row((5, 0), polarities=("fires",))}, 100)
    assert document == {"count_per_polarity": 100, "rules": {"704.5b": {"fires": 5}}}


def _real_chosen():
    counts = json.loads((RULES / forks.DIRECTED_COUNTS).read_text(encoding="utf-8"))
    return counts, forks.directed_rules(counts, reading.load_scenarios_by_rule(RULES),
                                     forks.registered_polarities(RULES))


def _real_needs(tmp_path, chosen):
    from argparse import Namespace

    from sealed.infrastructure.collection_flags import directed_fork_needs

    path = tmp_path / "p.json"
    path.write_text(json.dumps(forks.probabilities_document(chosen, 100)), encoding="utf-8")
    return directed_fork_needs(Namespace(
        directed_fork_probabilities=path, directed_fork_rules=tuple(chosen)))


def test_the_real_list_s_file_is_accepted_by_match_outcomes_at_its_counts_probabilities(
    tmp_path,
):
    """Every listed rule's registered scenario variants have one polarity (two would be refused)."""
    from price_predictor.domain.directed_fork_probabilities import directed_fork_probability

    _, chosen = _real_chosen()
    starting = _real_needs(tmp_path, chosen).probabilities()
    assert starting == {
        rule: directed_fork_probability(
            [dict(zip(("fires", "does_not_fire"), row.counts, strict=True))[polarity]
             for polarity in sorted(row.polarities)], 100)
        for rule, row in chosen.items() if row.polarities
    }
    # 118.12b is listed for the fires polarity natural play never shows, and
    # its directed forks' aimed records already fill it, so it starts at 0.
    assert (starting["118.12b"], starting["704.5f"]) == (0.0, 0.0)


def test_a_rule_at_1_filled_by_this_run_s_kept_forks_is_written_at_0_for_the_next_spawn(
    tmp_path,
):
    """DR1: 118.12b (fires 0 in the counts) once the workers' status lines report
    100 kept forks."""
    from price_predictor.domain.worker_status import SlotStatuses, directed_fork_tally_document
    from tests.unit.worker_status_line import directed_counts, status_line

    _, chosen = _real_chosen()
    slot = SlotStatuses()
    slot.add_line(status_line("a", directed={"118.12b": directed_counts(
        matched=130, drawn=110, budget_blocked=10, taken=100, kept=100)}))
    tally = directed_fork_tally_document([slot])
    assert _real_needs(tmp_path, chosen).probabilities(tally)["118.12b"] == 0.0


def test_701_24e_reaches_zero_once_its_fires_polarity_is_full(tmp_path):
    counts, _ = _real_chosen()
    counts["rules"].setdefault("701.24e", {}).setdefault("fires", {})["directed"] = 1000
    chosen = forks.directed_rules(counts, reading.load_scenarios_by_rule(RULES),
                               forks.registered_polarities(RULES))
    assert _real_needs(tmp_path, chosen).probabilities()["701.24e"] == 0.0


def test_the_subcommand_writes_the_file_when_asked(tmp_path, monkeypatch, capsys):
    rules = tmp_path / "rules"
    (rules / "scenarios").mkdir(parents=True)
    scenario = {
        "id": "121.2-1", "rules": ["121.2"], "title": "t", "record_kind": "resolution",
        "variants": [{"label": "base", "polarity": "fires", "delta": "", "expected": "e"},
                     {"label": "empty", "polarity": "does_not_fire", "delta": "d",
                      "expected": "e", "operation": "move_card"}],
        "cards": [],
        "detector": {"family": "sba_zone_move", "record_kind": "resolution", "outcome": "o",
                     "near_miss": "n", "params": {"check": "toughness_zero"}, "needs": []},
    }
    (rules / "scenarios" / "121.json").write_text(
        json.dumps({"unit": "121", "verified": True, "scenarios": [scenario]}), encoding="utf-8")
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps({
        "records": 1, "rules": {"121.2": {"does_not_fire": {"forge_ai": 40}}},
        "not_countable": [], "none": {}, "review": [],
    }), encoding="utf-8")
    (rules / "directed-fork-scenario-variants.tsv").write_text(
        "rule\tvariant\n121.2\tempty\n", encoding="utf-8")
    cards = tmp_path / "cards"
    cards.mkdir()
    out = tmp_path / "probabilities.json"
    monkeypatch.setattr(forks, "NOT_DIRECTED", {})
    monkeypatch.setattr(sys, "argv", [
        "rules_catalogue.py", "--rules-dir", str(rules), "directed-rules",
        "--counts", str(counts), "--cards-folder", str(cards),
        "--forge-editions-path", str(EDITIONS_FIXTURE),
        "--forge-cards-path", str(FORGE_CARDS_FIXTURE),
        "--probabilities-output", str(out), "--count-per-polarity", "100"])
    rc.main()
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "count_per_polarity": 100, "rules": {"121.2": {"does_not_fire": 40}}}
    assert (rules / "directed-fork-rules.txt").read_text(encoding="utf-8") == "121.2\n"
    manifest = json.loads((out.parent / "run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "finished"
    assert "directed-rules" in manifest["commands"][0]
    assert any(path.endswith("tests/fixtures/effects/editions") for path in manifest["inputs"])
