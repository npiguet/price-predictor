"""The pieces the encoder's R1/R2/Q2 counterfactual probes are built from
(scripts review Q45): r1b's flier pools and family-A summary, r1c's per-family
record, r2c's train-vs-val edit statistics."""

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


def _r2c_frame(n_train: int, n_val: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Base and ``swap_static`` rows: a train card's edit moves it by 0.02, a val card's by 0.01."""
    rows = []
    for split, n, shift in (("train", n_train, 0.02), ("val", n_val, 0.01)):
        for k in range(n):
            row = (0 if split == "train" else 100) + k
            for edit, move in (("base", 0.0), ("swap_static", shift)):
                rows.append({"split": split, "row": row, "edit": edit,
                             "score_play": 0.5 + move, "played_rate": 0.3 - move})
    frame = pd.DataFrame(rows)
    return frame, frame[frame["edit"] == "base"].set_index("row")


def test_r2c_edit_stats_compare_the_two_splits(encoder_probes):
    r2c = encoder_probes("r2c_placebo_split")
    frame, base = _r2c_frame(6, 5)

    entry, rows = r2c.edit_stats(frame, base, "swap_static")

    assert entry["train"]["n"] == 6 and entry["val"]["n"] == 5
    assert entry["train"]["median_abs_delta"] == pytest.approx(0.02)
    assert entry["ratio_train_over_val_median"] == pytest.approx(2.0)
    assert entry["ratio_ci95"] == pytest.approx([2.0, 2.0])
    assert [(r["edit"], r["split"]) for r in rows] == [("swap_static", "train"),
                                                       ("swap_static", "val")]


def test_r2c_edit_stats_leave_out_a_split_below_the_floor(encoder_probes):
    r2c = encoder_probes("r2c_placebo_split")
    frame, base = _r2c_frame(6, 4)

    entry, rows = r2c.edit_stats(frame, base, "swap_static")

    assert list(entry) == ["train"] and len(rows) == 1
