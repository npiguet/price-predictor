"""Unit tests for the pod-table projection.

The pod table is the only channel between Python and the Forge workers, so its
line format is a cross-language contract.
"""

from __future__ import annotations

import io
import json
import random

import pytest

from draft.domain.draft_geometry import Booster, Drafter, DraftGeometry, DraftRecord
from draft.domain.pod_table import (
    FORGE_NATIVE_LABEL,
    KIND_DECK,
    KIND_POOL,
    DrafterEntry,
    drafter_entries,
    format_drafter_entry,
    parse_drafter_entry,
    project,
    record_set_code,
    write_pod_table,
)


def _record(
    draft_id="d1",
    run_id="r1",
    agents=("gen4", "forge-full"),
    set_code="BLB",
    decks=None,
):
    decks = decks or [[f"{a}-card{i}" for i in range(3)] for a in agents]
    return DraftRecord(
        draft_id=draft_id,
        run_id=run_id,
        timestamp="2026-08-10T00:00:00Z",
        drafters=[
            Drafter(agent=a, deck=list(d), deck_score=1.0)
            for a, d in zip(agents, decks)
        ],
        boosters=[Booster(set_code=set_code, picks=["x"]) for _ in range(3)],
    )


class TestProjection:
    def test_one_entry_per_drafter(self):
        record = _record(agents=("gen4", "gen1", "forge-full"))
        assert len(drafter_entries(record)) == 3

    def test_row_carries_draft_and_set_and_label(self):
        row = drafter_entries(_record(agents=("gen4",), set_code="MH3"))[0]
        assert (row.draft_id, row.set_code, row.label) == ("d1", "MH3", "gen4")

    def test_every_drafter_is_deck_kind(self):
        assert all(r.kind == KIND_DECK for r in drafter_entries(_record()))

    def test_cards_are_the_recorded_deck(self):
        record = _record(agents=("gen4",), decks=[["Llanowar Elves", "Forest"]])
        assert drafter_entries(record)[0].cards == ("Llanowar Elves", "Forest")

    def test_set_code_comes_from_the_boosters(self):
        assert record_set_code(_record(set_code="OTJ")) == "OTJ"

    def test_project_streams_all_records(self):
        rows = list(project([_record("d1"), _record("d2")]))
        assert [r.draft_id for r in rows] == ["d1", "d1", "d2", "d2"]


class TestLineFormat:
    def test_field_order(self):
        row = DrafterEntry("d1", "BLB", "gen4", KIND_DECK, ("A", "B"))
        assert format_drafter_entry(row) == "d1;BLB;gen4;deck;A|B"

    def test_round_trip(self):
        row = DrafterEntry("d9", "MH3", "forge-full", KIND_DECK, ("A", "B", "C"))
        assert parse_drafter_entry(format_drafter_entry(row)) == row

    @pytest.mark.parametrize(
        "name",
        [
            "Ach! Hans, Run!",          # comma and exclamation
            "Yawgmoth's Will",          # apostrophe
            "Borrowing 100,000 Arrows",  # comma inside a number
            "(Wall of Wood)",           # parentheses
        ],
    )
    def test_awkward_card_names_survive_a_round_trip(self, name):
        row = DrafterEntry("d1", "BLB", "gen4", KIND_DECK, (name, "Forest"))
        assert parse_drafter_entry(format_drafter_entry(row)).cards == (name, "Forest")

    def test_no_field_separator_leaks_into_a_line(self):
        row = drafter_entries(_record(agents=("gen4",)))[0]
        assert format_drafter_entry(row).count(";") == 4


class TestWritePodTable:
    def test_writes_one_line_per_drafter_and_returns_the_count(self):
        buf = io.StringIO()
        written, _, _ = write_pod_table([_record("d1"), _record("d2")], buf)

        lines = buf.getvalue().splitlines()
        assert written == 4
        assert len(lines) == 4

    def test_pod_drafters_are_consecutive(self):
        buf = io.StringIO()
        write_pod_table([_record("d1"), _record("d2")], buf)

        ids = [line.split(";")[0] for line in buf.getvalue().splitlines()]
        assert ids == ["d1", "d1", "d2", "d2"]

    def test_every_line_parses_back(self):
        buf = io.StringIO()
        write_pod_table([_record()], buf)

        for line in buf.getvalue().splitlines():
            assert parse_drafter_entry(line).kind == KIND_DECK


class TestForgeNativeDiversion:
    """A share of forge-full drafters play a Forge-built deck from their draft pool (US4).

    ``forge-full`` names full-strength Forge *decisions* (against ``forge-r30`` /
    ``forge-r100``, which randomise 30% / 100% of picks); its deck is still built
    by the search or picker build method. A diverted drafter is Forge end to end, hence
    ``forge-native``.
    """

    def _pod(self, agents, packs=3, pack_size=2):
        """A record whose booster picks are reconstructible into each drafter's draft pool."""
        pod_size = len(agents)
        boosters = []
        for k in range(packs * pod_size):
            boosters.append(
                Booster(
                    set_code="BLB",
                    picks=[f"p{k}c{j}" for j in range(pack_size)],
                )
            )
        return DraftRecord(
            draft_id="d1",
            run_id="r1",
            timestamp="2026-08-10T00:00:00Z",
            drafters=[
                Drafter(agent=a, deck=[f"{a}-deck{i}" for i in range(3)], deck_score=1.0)
                for i, a in enumerate(agents)
            ],
            boosters=boosters,
        )

    def test_fraction_zero_diverts_nothing(self):
        rows = drafter_entries(self._pod(("forge-full", "gen4")), native_fraction=0.0)

        assert [r.kind for r in rows] == [KIND_DECK, KIND_DECK]
        assert [r.label for r in rows] == ["forge-full", "gen4"]

    def test_fraction_one_diverts_every_reference_drafter(self):
        rows = drafter_entries(self._pod(("forge-full", "gen4")), native_fraction=1.0)

        forge_row, gen4_row = rows
        assert (forge_row.label, forge_row.kind) == (FORGE_NATIVE_LABEL, KIND_POOL)
        assert (gen4_row.label, gen4_row.kind) == ("gen4", KIND_DECK)

    def test_only_forge_full_drafters_are_eligible(self):
        rows = drafter_entries(self._pod(("gen4", "gen1")), native_fraction=1.0)

        assert all(r.kind == KIND_DECK for r in rows)
        assert FORGE_NATIVE_LABEL not in {r.label for r in rows}

    def test_a_diverted_drafter_carries_its_draft_pool_not_its_deck(self):
        record = self._pod(("forge-full", "gen4"))
        row = drafter_entries(record, native_fraction=1.0)[0]

        geometry = DraftGeometry.from_record(record)
        assert row.cards == tuple(geometry.draft_pool(record, 0))
        assert row.cards != tuple(record.drafters[0].deck)

    def test_pool_is_larger_than_the_deck_it_replaces(self):
        record = self._pod(("forge-full", "gen4"))
        row = drafter_entries(record, native_fraction=1.0)[0]
        assert len(row.cards) == 3 * 2  # packs x pack_size

    def test_diverted_share_approaches_the_fraction(self):
        rng = random.Random(11)
        record = self._pod(("forge-full",) * 8)

        diverted = 0
        trials = 400
        for _ in range(trials):
            rows = drafter_entries(record, native_fraction=0.5, rng=rng)
            diverted += sum(1 for r in rows if r.label == FORGE_NATIVE_LABEL)

        share = diverted / (trials * 8)
        assert 0.45 < share < 0.55

    def test_write_pod_table_reports_reference_and_diverted_counts(self):
        buf = io.StringIO()
        record = self._pod(("forge-full", "forge-full", "gen4"))

        drafters, reference, diverted = write_pod_table(
            [record], buf, native_fraction=1.0,
        )

        assert (drafters, reference, diverted) == (3, 2, 2)

    def test_counts_are_zero_diverted_at_fraction_zero(self):
        buf = io.StringIO()
        record = self._pod(("forge-full", "gen4"))

        drafters, reference, diverted = write_pod_table([record], buf)

        assert (drafters, reference, diverted) == (2, 1, 0)

    def test_a_diverted_line_round_trips(self):
        buf = io.StringIO()
        write_pod_table([self._pod(("forge-full",) * 2)], buf, native_fraction=1.0)

        for line in buf.getvalue().splitlines():
            row = parse_drafter_entry(line)
            assert (row.label, row.kind) == (FORGE_NATIVE_LABEL, KIND_POOL)


class TestTrailingPartialLine:
    """FR-016: a corpus cut off mid-write projects its complete records only."""

    def test_partial_final_record_is_ignored(self, tmp_path):
        from draft.infrastructure.draft_record_io import read_records, record_to_dict

        corpus = tmp_path / "drafts.jsonl"
        complete = json.dumps(record_to_dict(_record("d1")))
        partial = json.dumps(record_to_dict(_record("d2")))[:40]
        corpus.write_text(f"{complete}\n{partial}", encoding="utf-8")

        rows = list(project(read_records(corpus)))

        assert {r.draft_id for r in rows} == {"d1"}
