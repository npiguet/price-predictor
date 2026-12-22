"""``generate_decks``: one generated deck per pool, and what a resumed run skips."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sealed.application.deck_building import Builder, generate_decks
from sealed.domain.deck import SealedPool
from sealed.domain.deck_search import DeckSearchSettings
from sealed.infrastructure.corpus_files import GeneratedDecksWriter, read_generated_decks
from tests.unit.sealed.application.deck_building.card_trees import card_tree, pool_of
from tests.unit.sealed.checkpoint_files import tiny_scorer

#: Three pools with disjoint card lists.
_THREE_POOLS = [
    SealedPool("MH3", pool_of("a")),
    SealedPool("BLB", pool_of("b")),
    SealedPool("RVR", pool_of("c")),
]
#: Short of the 23 embeddable cards a deck takes.
_SMALL = SealedPool("MKM", pool_of("s", 10))


@pytest.fixture(scope="module")
def builder(tmp_path_factory) -> Builder:
    """A builder over every card the pools name; its search takes no step."""
    names = [name for pool in [*_THREE_POOLS, _SMALL] for name in pool.cards]
    cards = card_tree(tmp_path_factory.mktemp("cards"), names)
    return Builder.searching(tiny_scorer().eval(), cards, DeckSearchSettings(max_iterations=0))


def _set_codes(output: Path) -> list[str]:
    return [deck.set_code for deck in read_generated_decks(output)]


@pytest.fixture
def run(builder, tmp_path):
    """Runs ``pools`` into ``decks.txt`` and returns the decks that call built."""
    def _run(pools, *, resume=False):
        writer = GeneratedDecksWriter(tmp_path / "decks.txt", "gen-test", resume=resume)
        return generate_decks(builder, pools, writer)

    return _run


def test_one_labelled_deck_is_written_per_pool(run, tmp_path):
    built = run(_THREE_POOLS)
    decks = read_generated_decks(tmp_path / "decks.txt")

    assert [(deck.label, deck.set_code) for deck in decks] == [
        ("gen-test", "MH3"), ("gen-test", "BLB"), ("gen-test", "RVR"),
    ]
    assert [list(deck.cards) for deck in decks] == built
    assert [len(deck) for deck in built] == [40, 40, 40]


def test_a_pool_no_deck_can_be_built_from_is_skipped(run, tmp_path):
    run([_SMALL, _THREE_POOLS[1]])
    assert _set_codes(tmp_path / "decks.txt") == ["BLB"]


def test_no_deck_at_all_leaves_an_empty_file(run, tmp_path):
    assert run([_SMALL]) == []
    assert (tmp_path / "decks.txt").read_text(encoding="utf-8") == ""


def test_the_run_is_logged_pool_by_pool(run, tmp_path, capsys):
    run([_SMALL, _THREE_POOLS[1]])
    logged = [re.sub(r"^\[[^]]*\] ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert logged == [
        "Building decks for 2 pools (label=gen-test, temperature 0, restarts=1)...",
        "  1/2 pools processed (0 decks written)",
        "  2/2 pools processed (1 decks written)",
        f"Done: 1 decks written to {tmp_path / 'decks.txt'}",
    ]


class TestResume:
    """``resume`` appends the decks of the pools the file has none of yet;
    without it the file is replaced."""

    def test_the_first_pool_done_is_not_built_again(self, run, tmp_path, capsys):
        output = tmp_path / "decks.txt"
        run(_THREE_POOLS[:1])
        first = output.read_text(encoding="utf-8")

        assert len(run(_THREE_POOLS, resume=True)) == 2
        assert output.read_text(encoding="utf-8").startswith(first)
        assert _set_codes(output) == ["MH3", "BLB", "RVR"]
        assert f"Resume: 1 decks already in {output}, skipping pools 1..1." in (
            capsys.readouterr().out)

    @pytest.mark.parametrize("existing", ["", None])
    def test_with_nothing_written_yet_it_starts_from_the_first_pool(self, run, tmp_path, existing):
        output = tmp_path / "decks.txt"
        if existing is not None:
            output.write_text(existing, encoding="utf-8")
        run(_THREE_POOLS, resume=True)
        assert _set_codes(output) == ["MH3", "BLB", "RVR"]

    def test_a_partial_last_line_is_cut_and_its_pool_built_again(self, run, tmp_path):
        output = tmp_path / "decks.txt"
        run(_THREE_POOLS[:1])
        with output.open("a", encoding="utf-8") as out:
            out.write("gen-test;BLB;b1|b2|par")
        run(_THREE_POOLS, resume=True)
        assert _set_codes(output) == ["MH3", "BLB", "RVR"]
        assert "|par" not in output.read_text(encoding="utf-8")

    def test_a_pool_that_gave_no_deck_is_not_counted_as_one(self, run, tmp_path, capsys):
        """The second pool's deck is the file's first line: continuing after as
        many pools as there are lines would build it again."""
        pools = [_SMALL, *_THREE_POOLS]
        run(pools[:2])
        run(pools, resume=True)
        assert _set_codes(tmp_path / "decks.txt") == ["MH3", "BLB", "RVR"]
        assert "skipping pools 1..2." in capsys.readouterr().out

    def test_a_finished_run_whose_last_pool_gave_no_deck_adds_none(self, run, tmp_path):
        pools = [_THREE_POOLS[0], _SMALL]
        run(pools)
        assert run(pools, resume=True) == []
        assert _set_codes(tmp_path / "decks.txt") == ["MH3"]

    def test_two_pools_of_the_same_set_are_told_apart(self, run, tmp_path):
        pools = [SealedPool("MH3", pool.cards) for pool in _THREE_POOLS]
        run(pools[:2])
        assert len(run(pools, resume=True)) == 1

    def test_a_file_that_holds_a_deck_twice_is_refused(self, run, tmp_path):
        output = tmp_path / "decks.txt"
        run(_THREE_POOLS[:1])
        twice = output.read_text(encoding="utf-8") * 2
        output.write_text(twice, encoding="utf-8")
        with pytest.raises(ValueError, match=r"--resume: line 2 of .*decks\.txt"):
            run(_THREE_POOLS, resume=True)
        assert output.read_text(encoding="utf-8") == twice

    def test_a_file_built_from_other_pools_is_refused(self, run):
        run(_THREE_POOLS[:1])
        with pytest.raises(ValueError, match="--resume: line 1 of"):
            run(_THREE_POOLS[1:], resume=True)

    def test_without_it_the_file_is_replaced(self, run, tmp_path):
        output = tmp_path / "decks.txt"
        output.write_text("old-label;FOO;old_card_1|old_card_2\n", encoding="utf-8")
        run(_THREE_POOLS)
        assert _set_codes(output) == ["MH3", "BLB", "RVR"]
