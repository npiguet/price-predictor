"""The pod table: what each drafter plays, and the lines the Java worker parses."""

from __future__ import annotations

import random

import pytest

from draft.domain.draft_record import DraftGeometry
from draft.infrastructure.draft_game_worker import PodTable
from tests.unit.draft.pods import pod


def _lines(table: PodTable, tmp_path) -> list[str]:
    table.write(tmp_path / "pods.txt")
    return (tmp_path / "pods.txt").read_text(encoding="utf-8").splitlines()


def test_every_drafter_plays_its_recorded_deck(tmp_path):
    records = [pod("gen4", "gen1"), pod("gen1", "forge-full", draft_id="d2")]
    records[0].drafters[0].deck[:] = ["Ach! Hans, Run!", "Borrowing 100,000 Arrows"]
    table = PodTable.of(iter(records))
    assert _lines(table, tmp_path) == [
        "d1;BLB;gen4;deck;Ach! Hans, Run!|Borrowing 100,000 Arrows",
        "d1;BLB;gen1;deck;deck1",
        "d2;BLB;gen1;deck;deck0",
        "d2;BLB;forge-full;deck;deck1",
    ]
    assert table.drafters == 4
    assert table.labels == ["forge-full", "gen1", "gen4"]
    assert table.diverted_line() is None


def test_a_diverted_drafter_is_forge_native_and_brings_its_pool(tmp_path):
    record = pod("forge-full", "gen4")
    table = PodTable.of([record], native_fraction=1.0)
    pool = DraftGeometry.from_record(record).draft_pool(record, 0)
    assert _lines(table, tmp_path) == [
        f"d1;BLB;forge-native;pool;{'|'.join(pool)}", "d1;BLB;gen4;deck;deck1"]
    assert table.labels == ["forge-native", "gen4"]


def test_the_diverted_share_is_the_fraction():
    table = PodTable.of([pod(*["forge-full"] * 8)] * 400, 0.5, random.Random(11))
    diverted = int(table.diverted_line().split()[1])
    assert 0.45 < diverted / table.drafters < 0.55


def test_the_diverted_are_counted_among_forge_s_drafters():
    assert PodTable.of([pod("forge-full", "forge-full", "gen4")], 1.0).diverted_line() == (
        "Forge-native: 2 of 2 forge-full drafters diverted to forge-native")
    assert PodTable.of([pod("gen1", "gen4")], 1.0).diverted_line() == (
        "Forge-native: 0 of 0 forge-full drafters diverted to forge-native")


@pytest.mark.parametrize(("agents", "without_mirrors", "with_mirrors"), [
    (("gen4", "gen1"), True, True), (("gen4", "gen4"), False, True), (("gen4",), False, False),
])
def test_a_pod_yields_a_pairing_of_two_names_or_of_one_as_a_mirror(
    agents, without_mirrors, with_mirrors,
):
    table = PodTable.of([pod(*agents)])
    assert table.can_pair(include_mirrors=False) == without_mirrors
    assert table.can_pair(include_mirrors=True) == with_mirrors


def test_drafters_of_two_pods_are_no_pairing():
    table = PodTable.of([pod("gen4"), pod("gen1", draft_id="d2")])
    assert not table.can_pair(include_mirrors=True)
