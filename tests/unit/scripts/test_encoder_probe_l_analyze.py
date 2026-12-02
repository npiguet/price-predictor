"""Pieces of ``l_analyze``'s sections (``l_analyze_parts``): the controls a
feature's channel regression is fitted over, and the verification sentence
on the cards the label snapshot lacks."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return lambda name: importlib.import_module(f"l_analyze_parts.{name}")


@pytest.fixture
def cards() -> pd.DataFrame:
    return pd.DataFrame({"mv": [1.0, 3.0, 5.0, np.nan], "is_creature": [1, 0, 1, np.nan],
                         "mv_b1": [0, 1, 0, 0], "mv_b2": [0, 0, 1, 0], "mv_b3": [0, 0, 0, 0]})


def test_an_mv_bucket_is_fitted_against_the_other_buckets_and_creatureness(parts, cards):
    effects = parts("effects")
    ctrl = effects.feature_controls(cards, "mv_b2", "all")
    assert len(ctrl) == 4
    assert np.array_equal(ctrl[1], cards.mv_b1) and np.array_equal(ctrl[2], cards.mv_b3)
    assert np.array_equal(ctrl[3], [1.0, 0.0, 1.0, 0.0])
    assert len(effects.feature_controls(cards, "mv_b2", effects.CREATURES_ONLY)) == 3


def test_any_other_feature_is_fitted_against_mv_and_creatureness_unless_it_is_one(parts, cards):
    effects = parts("effects")
    ctrl = effects.feature_controls(cards, "kw_flying", "all")
    assert len(ctrl) == 4
    assert np.array_equal(ctrl[1], [1.0, 3.0, 5.0, 0.0])        # MV, missing read as 0
    assert np.array_equal(ctrl[2], [1.0, 9.0, 25.0, 0.0])       # MV²
    assert len(effects.feature_controls(cards, "is_creature", "all")) == 3
    assert len(effects.feature_controls(cards, "kw_flying", effects.CREATURES_ONLY)) == 3


def test_the_omitted_cards_are_named_with_their_own_n_in_deck(parts):
    verification = parts("verification")
    med = pd.DataFrame({"card_name": ["Zap", "Bear", "Ant"], "n_in_deck": [7, 2, 1]})
    snap = pd.DataFrame({"card_name": ["Bear"]})
    assert verification.omitted_sentence(med, snap) == (
        "the recomputed corpus additionally contains 2 card(s) the snapshot omits: "
        "Ant (n_in_deck = 1), Zap (n_in_deck = 7).")
    assert verification.omitted_sentence(med[med.card_name == "Bear"], snap) == (
        "the snapshot holds every card of the recomputed corpus.")


def test_snapshot_rows_count_a_card_as_reproduced_only_when_everything_matches(parts):
    verification = parts("verification")
    base = {c: [1, 2] for c in verification.COUNTERS}
    base |= {c: [0.5, 0.25] for c, _ in verification.RATES}
    mm = pd.DataFrame(base | {f"{c}_s": [1, 3] for c in verification.COUNTERS}
                      | {s: [0.5, 0.25] for _, s in verification.RATES})
    rows, every = verification.snapshot_rows(mm)
    assert every.tolist() == [True, False]
    assert rows[0] == ["wins_when_played", "0.500000", 1]
