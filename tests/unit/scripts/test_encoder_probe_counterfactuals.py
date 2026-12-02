"""The pieces the encoder's R1/R2/Q2 counterfactual probes are built from
(scripts review Q45): r1b's flier pools and family-A summary, r1c's per-family
record."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS

BEAR = "mana cost: {1}{G}\ntypes: creature bear\npower toughness: 2/2"
BIRD = "mana cost: {1}{W}\ntypes: creature bird\npower toughness: 1/1"


@pytest.fixture
def encoder_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module


def test_flier_pools_sort_creatures_by_where_flying_is_written(encoder_probes):
    r1b = encoder_probes("r1b_line_attribution")
    texts = pd.Series([
        BIRD + "\nstatic: flying",                                   # single-line flier
        BIRD + "\nstatic: flying\nstatic: vigilance",                # multi-line flier
        BEAR,                                                        # non-flier
        BEAR + "\nstatic: CARDNAME can't block creatures with flying.",  # mentions flying
        "mana cost: {U}\ntypes: instant\nspell[1]: target creature gains flying.",
    ])
    lines = {i: [ln for ln in t.splitlines() if ln.strip()] for i, t in enumerate(texts)}

    pools = r1b.FlierPools.classify(lines, texts)

    assert (pools.singles, pools.multi, pools.nonfly) == ([0], [1], [2])


def test_family_a_summaries_skip_a_thin_family_and_count_off_manifold_cards(encoder_probes):
    r1b = encoder_probes("r1b_line_attribution")
    rng = np.random.default_rng(0)
    n = 8
    wide = pd.DataFrame({"family": ["single"] * n + ["multi"] * 2})
    for k, v in enumerate(r1b.FAMILY_A_VARIANTS):
        wide[f"score_play__{v}"] = rng.normal(size=len(wide)) + (k == 0)
        wide[f"manifold_dist__{v}"] = 0.1
    wide.loc[1, "manifold_dist__iii_grant_spell"] = r1b.GATE + 0.01

    out = r1b.family_a_summaries(wide)

    assert out["family_A_all"]["n"] == n
    assert out["family_A_all"]["n_off_manifold_any"] is None
    assert out["family_A_on_manifold"]["n"] == n - 1
    assert out["family_A_on_manifold"]["n_off_manifold_any"] == 1
    assert r1b.family_a_summaries(wide.iloc[1:6]).keys() == {"family_A_all"}
    assert r1b.family_a_summaries(wide.iloc[4:]) == {}


def _r1c_frame(r1c, n: int) -> pd.DataFrame:
    """Scored variants of ``n`` cards of one family: the flip moves every card down
    by 1 label unit, the line-order null by a little, one card is off-manifold."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        base = rng.normal()
        for variant, shift in (("base", 0.0), ("flip", -1.0), ("null_line_order", 0.01)):
            rows.append({"family": "a", "row": i, "variant": variant,
                         "score_play": base + shift * r1c.SD_SCORE_PLAY,
                         "manifold_dist": r1c.GATE + 1 if (i, variant) == (0, "flip") else 0.0})
    return pd.DataFrame(rows)


def test_r1c_family_record_reads_the_flip_against_its_nulls(encoder_probes):
    r1c = encoder_probes("r1c_scope_negation")

    rec = r1c.family_record(_r1c_frame(r1c, 6), "a")

    assert rec["n"] == 6
    assert rec["flip"]["mean_delta_sd_units"] == pytest.approx(-1.0)
    assert rec["flip"]["frac_negative"] == 1.0 and rec["flip"]["n_off_manifold"] == 1
    assert list(rec["nulls"]) == ["null_line_order"]
    assert rec["vs_nulls"]["null_line_order"]["frac_flip_exceeds_null"] == 1.0
    assert rec["flip_on_manifold_only"]["n"] == 5


def test_r1c_family_record_leaves_out_what_too_few_cards_carry(encoder_probes):
    r1c = encoder_probes("r1c_scope_negation")

    rec = r1c.family_record(_r1c_frame(r1c, 4), "a")

    assert rec["flip"]["n"] == 4
    assert rec["vs_nulls"] == {} and "flip_on_manifold_only" not in rec
    assert r1c.family_record(_r1c_frame(r1c, 2), "a").keys() == {"n", "vs_nulls"}
