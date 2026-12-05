"""T2's marginal-value pieces: the LOO sample, the leave-one-out tallies, the
two-colour context buckets, swap eligibility and the CSV cells."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scorer_probes import t2_marginal_values as t2

from sealed.domain import card_embedding_layout as layout


def test_round_robin_deals_one_deck_per_method_in_turn_up_to_the_cap():
    per_method = {"forge-best": ["f1", "f2", "f3"], "gen5": ["g1"], "gen4-512": ["h1", "h2"]}
    assert t2.round_robin(per_method, 10) == ["f1", "h1", "g1", "f2", "h2", "f3"]
    assert t2.round_robin(per_method, 4) == ["f1", "h1", "g1", "f2"]
    assert t2.round_robin({}, 3) == []


def test_loo_matrices_hold_the_deck_then_each_row_left_out():
    mat = np.arange(6.0).reshape(3, 2)
    mats = t2.loo_matrices(mat)
    assert [m.tolist() for m in mats] == [mat.tolist(), [[2, 3], [4, 5]], [[0, 1], [4, 5]],
                                          [[0, 1], [2, 3]]]
    assert len(t2.loo_matrices(mat, [2])) == 2


def test_a_deck_tally_centres_its_deltas_and_counts_a_repeated_card_twice():
    run = t2.LooRun(scoring=None, n_decks=1)
    run.tally(["a", "b", "a"], np.array([1.0, 0.5, 0.0, 0.5]))
    a, b = run.acc["a"], run.acc["b"]
    assert (a.n, a.delta, a.drel, a.deck_score) == (2, 1.0, pytest.approx(-1 / 3), 2.0)
    assert (b.n, b.delta, b.drel, b.deck_score) == (1, 1.0, pytest.approx(1 / 3), 1.0)
    assert run.n_ok == 1


def _deck(n_cards, pips):
    """A deck matrix whose nonland cards carry ``pips`` (one WUBRG row for all)."""
    mat = np.zeros((n_cards, 2 + layout.FEATURE_COUNT), dtype=np.float32)
    mat[:, 2 + layout.COLOR_PIPS.start:2 + layout.COLOR_PIPS.stop] = pips
    return mat


def test_pair_buckets_take_two_colour_decks_of_the_context_shape_one_per_set():
    buckets = t2.PairBuckets(per_pair=2)
    wu = _deck(23, [1, 1, 0, 0, 0])
    buckets.offer("AAA", ["x"], wu)
    buckets.offer("AAA", ["y"], wu)                         # same set again
    buckets.offer("BBB", ["z"], _deck(30, [1, 1, 0, 0, 0]))  # too many cards
    buckets.offer("CCC", ["w"], _deck(23, [1, 1, 1, 0, 0]))  # three colours
    assert [(s, n) for s, n, _ in buckets.buckets[("W", "U")]] == [("AAA", ["x"])]
    assert not buckets.full()


def test_each_card_goes_to_the_first_contexts_its_colours_fit(capsys):
    ctx = [SimpleNamespace(pair_set=frozenset(p)) for p in ("WU", "WB", "UB")]
    universe = SimpleNamespace(colors=[frozenset("W"), frozenset("WU"), frozenset("WUB"),
                                       frozenset()])
    assert t2.eligible(ctx, universe, 2) == [[0, 1, 3], [0, 3], []]
    assert "1 cards have no eligible context" in capsys.readouterr().out


def test_csv_cells():
    assert t2.loo_cells(None) == {"n_loo_contexts": 0}
    tally = t2.LooTally(drel=0.3, delta=0.6, n=3, deck_score=-3.0)
    assert t2.loo_cells(tally) == {"n_loo_contexts": 3, "v_loo_rel": 0.1, "v_loo_raw": 0.2,
                                   "mean_deck_score": -1.0}
    rec = {"shrunk_play_score": 0.05, "shrunk_cast_lift": float("nan"),
           "wins_when_in_deck": 10.0, "losses_when_in_deck": None}
    assert t2.label_cells(rec) == {"shrunk_play_score": 0.05, "shrunk_draw_score": "",
                                   "shrunk_played_rate": "", "shrunk_cast_lift": "", "n_obs": 10}
    assert t2.label_cells(None) == {} and t2.rarity_cells(None) == {}
    assert [t2.csv_cell(v) for v in (True, np.bool_(False), 1.23456789, "x")] == [
        1, 0, 1.234568, "x"]
