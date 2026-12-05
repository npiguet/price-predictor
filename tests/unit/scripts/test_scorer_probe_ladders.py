"""T3's ladder machinery: the greedy swap matching, the rungs, the keys and the
E/F context sampler."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
from scorer_probes import probe_lib as pl
from scorer_probes import t3_ladders as t3
from scorer_probes.probe_lib import Context

DEFAULTS = {"mv": 2.0, "colors": "W", "is_creature": True, "is_land": False, "qv": 0.0,
            "produces": "", "pips": [1, 0, 0, 0, 0], "hybrid": False}


def _card(**facts):
    """A CardInfo stand-in: the DEFAULTS with ``facts`` over them."""
    card = {**DEFAULTS, **facts}
    return SimpleNamespace(**{**card, "colors": frozenset(card["colors"]),
                              "produces": frozenset(card["produces"]),
                              "pips": np.array(card["pips"])})


class Book:
    def __init__(self, cards):
        self.cards = cards

    def get(self, name):
        return self.cards[name]


def test_swapped_replaces_the_named_slots():
    assert pl.swapped(("a", "b", "c"), {0: "x", 2: "y"}) == ["x", "b", "y"]


def test_pool_pick_takes_the_lowest_key_and_the_first_on_a_tie():
    book = Book({"p": _card(qv=0.1), "q": _card(qv=0.3), "r": _card(qv=0.3), "o": _card()})
    pool = pl.Pool(book, ["p", "q", "r"])
    by_qv = lambda oi, ci: -ci.qv  # noqa: E731
    assert pool.pick(book.get("o"), by_qv) == 1
    assert pool.pick(book.get("o"), by_qv, {1}) == 2
    assert pool.pick(book.get("o"), lambda oi, ci: None) is None


def test_pool_pairs_skip_an_unmatched_slot_and_stop_at_kmax():
    book = Book({"d0": _card(mv=9), "d1": _card(mv=2), "d2": _card(mv=3), "d3": _card(mv=2),
                 "p": _card(mv=2), "q": _card(mv=3)})
    pool = pl.Pool(book, ["p", "q"])
    pairs = pool.pairs(["d0", "d1", "d2", "d3"], [0, 1, 2, 3], 2, t3.mv_matched)
    assert pairs == [(1, "p"), (2, "q")]


def test_walk_builds_one_rung_per_swap_count():
    rungs = t3.walk(["a", "b", "c"], [(0, "x"), (2, "y")], len, sign=-1)
    assert [(r.rung, r.names) for r in rungs] == [(-1, ["x", "b", "c"]), (-2, ["x", "b", "y"])]


def test_curve_and_mv_keys():
    main = frozenset("W")
    out = _card(mv=4)
    assert t3.CurveShift(-1, main)(out, _card(mv=2)) == (0, 0, 0.0)
    assert t3.CurveShift(-1, main)(out, _card(mv=3)) is None
    assert t3.CurveShift(+1, main)(out, _card(mv=6, colors="U")) is None
    assert t3.AtMV(main)(out, _card(mv=4, is_creature=False)) == (0, 1, 0.0)
    assert t3.AtMV(main, 3)(out, _card(mv=4)) is None


def _ctx(avail, main=("W", "U")):
    return Context(cid=0, set_code="S", deck=[], avail=Counter(avail), main=main, n_colors=2)


def test_splash_setup_picks_the_colour_with_most_nonlands_or_with_a_fixer():
    book = Book({"r1": _card(colors="R", pips=[0, 0, 0, 1, 0]),
                 "g1": _card(colors="G", pips=[0, 0, 0, 0, 1]),
                 "g2": _card(colors="G", pips=[0, 0, 0, 0, 1]),
                 "rl": _card(colors="", is_land=True, produces="RW")})
    ctx = _ctx({"r1": 1, "g1": 1, "g2": 1, "rl": 1})
    assert t3.splash_setup(ctx, book).colour == "G"
    with_land = t3.splash_setup(ctx, book, require_land=True)
    assert (with_land.colour, with_land.nonlands, with_land.lands) == ("R", ["r1"], ["rl"])
    assert t3.splash_setup(_ctx({"g1": 1}), book, require_land=True) is None


def _sampled(splash, fixing):
    return t3.Sampled(_ctx({}), splash, fixing)


def test_the_sampler_fills_the_base_then_takes_only_wanted_extras():
    sampler = t3.ContextSampler(n_ctx=1, n_ef=1, scan_cap=10)
    sampler.offer(_sampled(False, False))
    sampler.offer(_sampled(False, False))
    sampler.offer(_sampled(True, False))
    assert not sampler.done
    sampler.offer(_sampled(True, True))
    assert (len(sampler.base), len(sampler.extra), sampler.scanned) == (1, 2, 4)
    assert sampler.done


def test_the_sampler_stops_at_its_scan_cap():
    sampler = t3.ContextSampler(n_ctx=5, n_ef=5, scan_cap=2)
    stream = iter([SimpleNamespace(n_colors=3)] * 5)
    sampler.take(stream, None)
    assert sampler.scanned == 2 and len(list(stream)) == 3
