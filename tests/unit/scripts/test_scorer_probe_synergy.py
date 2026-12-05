"""T4's parts: the context decks, the curated entries and their drop reasons,
and the P-A, P-B and P-C selection rules."""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
from scorer_probes import probe_lib as pl
from scorer_probes.t4_synergy_parts import probe_a, probe_b, probe_c
from scorer_probes.t4_synergy_parts.context import (
    ContextDeck,
    DeckCaps,
    Setup,
    build_set_pools,
)
from scorer_probes.t4_synergy_parts.entries import (
    mechanism_family,
    pick_mismatch,
    prepare_entries,
)

DEFAULTS = {"is_land": False, "hybrid": False, "is_creature": True, "is_removal": False,
            "colors": "W", "pips": [1, 0, 0, 0, 0], "qv": 0.05, "q": 0.05}


def _card(**facts):
    """A CardInfo stand-in: the DEFAULTS with ``facts`` over them."""
    card = {**DEFAULTS, **facts}
    return SimpleNamespace(**{**card, "colors": frozenset(card["colors"]),
                              "pips": np.array(card["pips"], dtype=float)})


class Book:
    def __init__(self, cards):
        self.cards = cards

    def get(self, name):
        return self.cards.get(name)


def _raw(payoff, control, enablers, **fields):
    """An entry as synergy_pairs.json holds it, ``fields`` over the defaults."""
    return {"set": "XXX", "payoff": payoff, "control": control, "enablers": enablers,
            "mechanism": "heroic payoff", "strength": "strong", **fields}


def test_prepare_entries_names_every_drop_reason_in_check_order():
    book = Book({"Pay": _card(), "Ctl": _card(), "E1": _card(qv=0.1), "E2": _card(qv=0.3),
                 "Gate": _card(is_land=True)})
    entries, dropped = prepare_entries([
        _raw("Pay", "Ctl", ["E1", "E2"]),
        _raw("NoPay", "NoCtl", ["E1"]),
        _raw("Pay", "Ctl", ["Missing", "Gate"]),
        _raw("Pay", "Ctl", []),
    ], book)
    assert [(e.idx, e.enablers, round(e.enabler_q, 6)) for e in entries] == [
        (0, ["E1", "E2"], 0.2)]
    assert [(d["idx"], d["reason"]) for d in dropped] == [
        (1, "unresolvable payoff 'NoPay'; unresolvable control 'NoCtl'"),
        (2, "unresolvable enabler 'Missing'; land enablers ['Gate']; no usable enablers"),
        (3, "no usable enablers"),
    ]
    assert list(dropped[0]) == ["idx", "set", "payoff", "mechanism", "reason"]


def test_mechanism_family_takes_the_first_family_a_keyword_hits():
    assert mechanism_family("Heroic payoff + cheap spells") == "targeting"
    assert mechanism_family("sacrifice outlet + tokens that count counters") == "sacrifice"
    assert mechanism_family("something new") == "other"


def test_pick_mismatch_prefers_another_family_of_the_same_set():
    book = Book({n: _card() for n in ("P0", "C0", "a", "b", "P1", "C1", "c", "d",
                                       "P2", "C2", "e", "f", "P3", "C3", "g")})
    entries, _ = prepare_entries([
        _raw("P0", "C0", ["a", "b"], set="AAA", mechanism="heroic"),
        _raw("P1", "C1", ["c", "d"], set="BBB", mechanism="landfall"),  # other set
        _raw("P2", "C2", ["e", "f"], set="AAA", mechanism="landfall"),  # same set: chosen
        _raw("P3", "C3", ["g"], set="AAA", mechanism="energy"),         # too few enablers
    ], book)
    mis = pick_mismatch(entries, 0, 2)
    assert (mis.enablers, mis.source_payoff, mis.same_set) == (["e", "f"], "P2", True)
    assert pick_mismatch(entries[:1], 0, 2) is None


def _deck(book, cards, method="forge-best", did=0):
    return ContextDeck.of(book, pl.MatchDeck(method, "AAA", tuple(cards), 0), did)


def test_context_deck_ranks_its_fillers_by_label_and_reads_pip_colours():
    cards = {f"s{i}": _card(qv=0.1 * (8 - i)) for i in range(8)}
    cards |= {"blue": _card(qv=0.0, pips=[0, 1, 0, 0, 0], is_removal=True),
              "land": _card(is_land=True, pips=[0, 0, 0, 0, 0])}
    book = Book(cards)
    deck = _deck(book, [*cards, "Plains"])
    assert deck.names == tuple(cards) and deck.colors == {"W", "U"}
    assert deck.fillers[:3] == [8, 7, 6] and deck.n_removal == 1 and deck.preferred
    assert _deck(book, ["s0", "s1", "land"]) is None
    assert _deck(book, [*cards, "missing"]) is None


def test_deck_caps_and_set_pools():
    caps = DeckCaps(preferred=5, other=2)
    assert (caps.cap(("AAA", True)), caps.cap(("AAA", False))) == (5, 2)
    decks = [SimpleNamespace(names=("a", "a", "b")), SimpleNamespace(names=("b", "c"))]
    assert build_set_pools({"AAA": decks}) == {"AAA": Counter({"b": 2, "a": 1, "c": 1})}


def test_dose_flaw_and_rank():
    book = Book({n: _card(qv=0.1 * i) for i, n in enumerate(
        ["Pay", "Ctl", "E1", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])})
    entries, _ = prepare_entries([_raw("Pay", "Ctl", ["E1"], set="AAA")], book)
    dose = probe_a.Dose(0, entries[0], 1, None, frozenset("W"))
    nonlands = [f"s{i}" for i in range(8)]
    assert dose.flaw(_deck(book, nonlands)) is None
    assert dose.flaw(_deck(book, [*nonlands, "E1"])) == "already_has_a_card"
    assert dose.rank(_deck(book, nonlands, "gen3", 4)) == (True, False, False, 4)


def test_pick_b_cards_takes_each_sets_best_before_any_second():
    book = Book({"hi": _card(q=0.2), "x": _card(), "y": _card(), "z": _card(),
                 "nonland": _card(is_creature=False), "hyb": _card(hybrid=True)})
    setup = Setup(book, None, {}, {
        "AAA": Counter({"x": 9, "y": 5, "z": 1, "hi": 50, "nonland": 50, "hyb": 50}),
        "BBB": Counter({"z": 3})})
    assert probe_b.pick_b_cards(setup, 10) == [
        {"card": "x", "set": "AAA"}, {"card": "z", "set": "BBB"}, {"card": "y", "set": "AAA"}]
    assert probe_b.pick_b_cards(setup, 1) == [{"card": "x", "set": "AAA"}]


def test_c_order_puts_preferred_decks_first_in_a_seeded_shuffle():
    decks = [SimpleNamespace(preferred=i % 2 == 0, did=i) for i in range(10)]
    order = probe_c.c_order(decks, random.Random(42))
    assert [d.preferred for d in order] == [True] * 5 + [False] * 5
    assert order == probe_c.c_order(list(reversed(decks)), random.Random(42))


def test_prefixes_add_one_deck_per_swap_count():
    bank = pl.DeckBank(lambda name: np.zeros(3))
    ctx = SimpleNamespace(names=("a", "b", "c"))
    rungs = probe_c.prefixes(bank, ctx, [(0, "x"), (2, "y")], -1)
    assert list(rungs) == [-1, -2]
    assert [bank.keys[i] for i in rungs.values()] == [("b", "c", "x"), ("b", "x", "y")]
