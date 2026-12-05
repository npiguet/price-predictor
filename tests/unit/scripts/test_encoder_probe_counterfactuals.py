"""The pieces the encoder's R1/R2/Q2 counterfactual probes are built from
(scripts review Q45): r1b's flier pools and family-A summary, r1c's per-family
record, r2c's training-vs-validation edit statistics, r2a's splits and decile rows, q2's
line buckets and attention statistics."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from price_predictor.domain.tokenizer import MtgTokenizer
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
        wide[f"play_score__{v}"] = rng.normal(size=len(wide)) + (k == 0)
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
                         "play_score": base + shift * r1c.SD_PLAY_SCORE,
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


def _r2c_frame(n_training: int, n_validation: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Base and ``swap_static`` rows: a training card's edit moves it by 0.02, a
    validation card's by 0.01."""
    rows = []
    for split, n, shift in (("training", n_training, 0.02), ("validation", n_validation, 0.01)):
        for k in range(n):
            row = (0 if split == "training" else 100) + k
            for edit, move in (("base", 0.0), ("swap_static", shift)):
                rows.append({"split": split, "row": row, "edit": edit,
                             "play_score": 0.5 + move, "played_rate": 0.3 - move})
    frame = pd.DataFrame(rows)
    return frame, frame[frame["edit"] == "base"].set_index("row")


def test_r2c_edit_stats_compare_the_two_splits(encoder_probes):
    r2c = encoder_probes("r2c_placebo_split")
    frame, base = _r2c_frame(6, 5)

    entry, rows = r2c.edit_stats(frame, base, "swap_static")

    assert entry["training"]["n"] == 6 and entry["validation"]["n"] == 5
    assert entry["training"]["median_abs_delta"] == pytest.approx(0.02)
    assert entry["ratio_training_over_validation_median"] == pytest.approx(2.0)
    assert entry["ratio_ci95"] == pytest.approx([2.0, 2.0])
    assert [(r["edit"], r["split"]) for r in rows] == [("swap_static", "training"),
                                                       ("swap_static", "validation")]


def test_r2c_edit_stats_leave_out_a_split_below_the_floor(encoder_probes):
    r2c = encoder_probes("r2c_placebo_split")
    frame, base = _r2c_frame(6, 4)

    entry, rows = r2c.edit_stats(frame, base, "swap_static")

    assert list(entry) == ["training"] and len(rows) == 1


def test_r2a_splits_halve_the_training_split(encoder_probes):
    r2a = encoder_probes("r2a_memorization")
    join = pd.DataFrame({"split": ["training"] * 9 + ["validation"] * 3})

    splits = r2a.Splits.draw(join)

    assert splits.half.sum() == 4 and not (splits.half & ~splits.is_training).any()
    assert (splits.training_other_half == (splits.is_training & ~splits.half)).all()
    assert splits.is_validation.sum() == 3


def test_r2a_deciles_cover_every_row(encoder_probes):
    r2a = encoder_probes("r2a_memorization")
    edges, decile = r2a.n_in_deck_deciles(np.arange(1.0, 101.0))
    assert np.isinf(edges[0]) and np.isinf(edges[-1])
    assert np.bincount(decile).tolist() == [10] * 10


def test_r2a_decile_record_leaves_out_a_thin_cell(encoder_probes):
    r2a, pl = encoder_probes("r2a_memorization"), encoder_probes("probe_lib")
    n = 80
    rng = np.random.default_rng(4)
    y = rng.normal(size=n)
    label = pl.Label(y, np.ones(n), np.ones(n, dtype=bool))
    pred = y + 0.1 * rng.normal(size=n)
    hf = r2a.LabelFit(label, np.zeros(n, dtype=bool), 1.0, pred, pred, pred)
    is_training = np.arange(n) < 70
    splits = r2a.Splits(is_training, ~is_training, np.zeros(n, dtype=bool), is_training)
    n_in_deck = np.full(n, 300.0)

    rec = r2a.decile_record("play_score", hf, splits,
                            r2a.Decile(0, np.ones(n, dtype=bool), n_in_deck))

    assert rec["reliability"] == 0.731
    assert rec["n_training_other_half"] == 70 and "r2_validation" not in rec
    assert rec["frac_explainable_training_other_half"] == pytest.approx(
        rec["r2_training_other_half"] / 0.731)
    assert "honest_r2_validation" not in rec and rec["fidelity_r2_all"] > 0.9


def test_q2_line_buckets_follow_the_line_key(encoder_probes):
    q2 = encoder_probes("q2_attention")
    assert [q2.line_bucket(ln) for ln in (
        "mana cost: {1}{G}", "types: creature bear", "power toughness: 2/2",
        "static: flying", "spell[1]: draw a card.", "ALTERNATE",
    )] == ["cost", "types", "pt", "keyword", "body", "body"]
    assert q2.normalize_text("types: land\n\nstatic: flying").endswith("\nmana cost: none")
    assert q2.normalize_text(BEAR) == BEAR


def test_q2_tokenised_cards_drop_a_card_longer_than_the_encoder_reads(encoder_probes):
    q2 = encoder_probes("q2_attention")
    tokenizer = MtgTokenizer({"[PAD]": 0, "[UNK]": 1})
    join = pd.DataFrame({"name": ["Bear", "Big"],
                         "text": [BEAR, BEAR + "\nstatic: flying\nstatic: vigilance"]})
    runner = SimpleNamespace(tokenizer=tokenizer,
                             max_seq_len=len(tokenizer.tokenize(BEAR)))

    cards = q2.tokenised_cards(join, ([0, 1], {0: "creature", 1: "creature"}), runner)

    assert cards.names == ["Bear"] and cards.dropped == 1
    assert cards.buckets[0][:3] == ["label", "label", "label"]
    assert set(cards.buckets[0]) == {"label", "cost", "types", "pt"}


def test_q2_attention_stats_of_uniform_attention(encoder_probes):
    q2 = encoder_probes("q2_attention")
    stats = q2.AttentionStats(2)
    b = ["label", "cost", "body", "body"]
    toks = ["mana", "{G}", "draw", "draw"]
    for _ in range(q2.MIN_TOKEN_COUNT // 2):
        stats.add(np.full((2, 4), 0.25), b, toks, {"name": "x", "kind": "spell"})

    share = stats.bucket_share(q2.MIN_TOKEN_COUNT // 2)
    assert share.loc[0, "body"] == pytest.approx(0.5)
    assert share.iloc[-1]["query"] == "token-share"
    assert stats.entropy_table()["mean_entropy_norm"].tolist() == pytest.approx([1.0, 1.0])
    assert stats.top_tokens().loc[0, "top_tokens"] == "draw(0.250)"
    assert list(stats.per_card_rows[0]) == ["name", "kind", "n_tok", "ent0", "ent1"]
