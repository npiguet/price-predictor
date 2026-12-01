"""The scorer probes' shared harness: the typed ``CardBook`` entry."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scorer_probes import probe_lib as pl

from price_predictor.domain.card_text import ConvertedCardText
from sealed.domain import card_embedding_layout as layout
from sealed.domain.deterministic_features import parse_deterministic_features

TEXTS = {
    "Shivan Dragon": "name: shivan dragon\nmana cost: {4}{R}{R}\ntypes: creature dragon\n"
                     "power toughness: 5/5\nstatic: flying",
    "Murder": "name: murder\nmana cost: {1}{B}{B}\ntypes: instant\n"
              "spell[1]: destroy target creature.",
    "Boros Guildgate": "name: boros guildgate\ntypes: land gate\n"
                       "activated[1]: {T}: Add {R} or {W}.",
    "Kitchen Finks": "name: kitchen finks\nmana cost: {1}{G/W}{G/W}\ntypes: creature ouphe\n"
                     "power toughness: 3/2",
    "Fire // Ice": "name: fire\nmana cost: {1}{R}\ntypes: instant\n"
                   "spell[1]: fire deals 2 damage divided as you choose.\nALTERNATE\n"
                   "name: ice\nmana cost: {1}{U}\ntypes: instant\nspell[1]: tap target permanent.",
    "No Embedding": "name: no embedding\nmana cost: {W}\ntypes: instant",
}
LABELS = {"Shivan Dragon": 0.08, "Murder": None, "Kitchen Finks": 0.02, "Fire // Ice": 0.04}
WIN_RATES = {name: {"shrunk_score_play": q} for name, q in LABELS.items()}


def _probe():
    texts = {n: ConvertedCardText(t) for n, t in TEXTS.items()}
    embs = {n: np.concatenate([np.full(4, float(i)), parse_deterministic_features(t)])
            for i, (n, t) in enumerate(texts.items()) if n != "No Embedding"}
    return SimpleNamespace(locator=SimpleNamespace(load_text=texts.get),
                           embedding=lambda n: None if pl.is_basic(n) else embs.get(n))


def test_an_entry_holds_the_card_its_deterministic_facts_and_its_label():
    info = pl.CardBook(_probe(), WIN_RATES).get("Shivan Dragon")
    assert info.card.name == "shivan dragon"
    assert info.emb.dtype == np.float32 and info.emb.shape == (4 + layout.FEATURE_COUNT,)
    assert (info.is_land, info.mv, info.colors, info.produces) == (False, 6.0, {"R"}, frozenset())
    assert info.pips.tolist() == [0, 0, 0, 2, 0]
    assert info.is_creature and not info.is_removal and not info.hybrid
    assert (info.q, info.qv) == (0.08, None)


def test_unusable_cards_have_no_entry():
    book = pl.CardBook(_probe(), WIN_RATES)
    assert book.get("Plains") is None
    assert book.get("No Embedding") is None
    assert book.get("Not A Card") is None


def test_hybrid_multiface_land_and_removal_flags():
    book = pl.CardBook(_probe(), WIN_RATES)
    assert book.get("Kitchen Finks").hybrid
    assert book.get("Fire // Ice").is_multiface
    gate = book.get("Boros Guildgate")
    assert gate.is_land and gate.produces == {"R", "W"} and not gate.is_creature
    assert book.get("Murder").is_removal


@pytest.mark.parametrize(("fallback", "murder_qv"), [(0.0, 0.0), ("median", 0.04)])
def test_qv_falls_back_where_the_label_is_blank(fallback, murder_qv):
    book = pl.CardBook(_probe(), WIN_RATES, q_fallback=fallback)
    assert book.get("Murder").q is None and book.get("Murder").qv == murder_qv
    assert book.get("Shivan Dragon").qv == 0.08


def test_median_label_skips_blank_labels():
    assert pl.median_label(WIN_RATES) == 0.04
    assert pl.median_label({}) == 0.0


def test_colours_from_flags_or_from_pips():
    det = np.zeros(layout.FEATURE_COUNT)
    det[layout.COLOR_PIPS] = [0, 0, 1, 0, 0]
    det[layout.COLOR_FLAGS] = [0, 0, 0, 0, 0]        # devoid: no colour flag
    block = pl.DetBlock.of(np.concatenate([np.ones(3), det]))
    assert block.colours(pl.ColourSource.PIPS) == {"B"}
    assert block.colours(pl.ColourSource.FLAGS) == frozenset()
