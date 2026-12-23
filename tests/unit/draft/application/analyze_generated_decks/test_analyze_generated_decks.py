"""One agent's decks and deck scores in a drafts corpus."""

from __future__ import annotations

from draft.application.analyze_generated_decks import agent_decks
from draft.domain.draft_record import Booster, Drafter, DraftRecord


def _record(*drafters: Drafter) -> DraftRecord:
    return DraftRecord(
        draft_id="d", run_id="r", timestamp="t", drafters=list(drafters),
        boosters=[Booster("BLB", ["A"]), Booster("BLB", ["B"])])


_RECORDS = [
    _record(Drafter("draft-agent", ["Plains"] * 40, 6.0),
            Drafter("forge-full", ["Forest"] * 40, 5.0)),
    _record(Drafter("draft-agent", ["Island"] * 40, 8.5), Drafter("forge-full", [], None)),
]


def test_only_the_agent_s_decks_are_taken_with_their_set():
    found = agent_decks(_RECORDS, "draft-agent")
    assert [(d.label, d.set_code, d.cards[0]) for d in found.decks] == [
        ("draft-agent", "BLB", "Plains"), ("draft-agent", "BLB", "Island")]
    assert found.score_section == (
        "=== Deck score (per label) ===\n  draft-agent : mean=7.25 median=7.25 (n=2)")


def test_a_failed_build_has_neither_deck_nor_score():
    found = agent_decks(_RECORDS, "forge-full")
    assert len(found.decks) == 1
    assert "mean=5.00 median=5.00 (n=1)" in found.score_section


def test_an_agent_without_drafters_leaves_the_names_that_have_some():
    found = agent_decks(_RECORDS, "gen-9")
    assert found.decks == []
    assert found.available_agents == ["draft-agent", "forge-full"]
