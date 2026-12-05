"""T7's parts: quantile bins, the label lookup, the aligned-pair sampler, and
the pure pieces of probes A, B, C, D1 and D2."""

from __future__ import annotations

import math

import numpy as np
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank
from scorer_probes.t7_artifacts_parts.calibration import set_spread
from scorer_probes.t7_artifacts_parts.common import (
    AlignedPair,
    LabelOf,
    PairSampler,
    quantile_bins,
)
from scorer_probes.t7_artifacts_parts.fingerprint import complete_rows
from scorer_probes.t7_artifacts_parts.forge_joins import labelled, matched_control
from scorer_probes.t7_artifacts_parts.land_count import VARIANTS, VariantScores, variants
from scorer_probes.t7_artifacts_parts.siblings import pair_agreement, swap_lists

from sealed.domain import card_embedding_layout as layout


def test_quantile_bins_merge_tied_edges_and_drop_empty_bins():
    x = np.array([0.0] * 8 + [10.0])
    bins = quantile_bins(x, cap=4, per_bin=1)
    assert [(b.index, b.lo, b.hi) for b in bins] == [(0, 0.0, 10.0)]
    assert bins[0].sel.all()
    assert len(quantile_bins(np.arange(10.0), cap=10, per_bin=10)) == 2


def test_label_of_falls_back_for_unlabelled_cards():
    label = LabelOf({"a": {"shrunk_play_score": 0.2}, "b": {"shrunk_play_score": None}}, 0.05)
    assert (label("a"), label("b"), label("c")) == (0.2, 0.05, 0.05)


def _emb(land: bool, mv: float) -> np.ndarray:
    e = np.zeros(8 + pl.FC, dtype=np.float32)
    e[-pl.FC + layout.IS_LAND] = float(land)
    e[-pl.FC + layout.MANA_VALUE] = mv
    return e


def _write_corpus(tmp_path, lines):
    pools = tmp_path / "pools.txt"
    decks = tmp_path / "decks.txt"
    pools.write_text("".join(f"{s};{'|'.join(p)}\n" for s, p, _, _ in lines),
                     encoding="utf-8")
    decks.write_text("".join(f"gen4-256;{s};{'|'.join(d)}\n" for _, _, s, d in lines),
                     encoding="utf-8")
    return pl.ContextCorpus(pools, decks)


def test_the_pair_sampler_keeps_usable_pairs_and_counts_skips(tmp_path):
    vecs = {"gate": _emb(True, 0), **{f"s{i}": _emb(False, i) for i in range(8)}}
    bank = DeckBank(vecs.get)
    nonlands = ["s1", "s2", "s3", "s4"]
    corpus = _write_corpus(tmp_path, [
        ("M10", nonlands + ["gate", "s5", "s5", "nope"], "M10", nonlands + ["gate", "Forest"]),
        ("M10", nonlands, "M10", nonlands),                          # nothing unused
        ("M10", ["s1", "s2"], "M10", ["s1", "s2"]),              # too few nonland cards
        ("M10", nonlands, "M10", nonlands + ["s6"]),                 # deck not in pool
        ("M11", nonlands + ["s5"], "M10", nonlands),                 # set mismatch
    ])
    pairs, stats = PairSampler(bank, LabelOf({}, 0.0)).sample(corpus, 10)
    assert len(pairs) == 1
    p = pairs[0]
    assert (p.line, p.lands, p.nonlands, p.unused) == (0, ["gate"], nonlands, ["s5", "s5"])
    assert p.avg_nonland_mv == 2.5 and p.deck == ["gate"] + nonlands
    assert stats["no_unused_nonland"] == 1 and stats["too_few_nonlands"] == 1
    assert stats["deck_not_in_pool"] == 1 and stats["set_mismatch"] == 1
    assert stats["pool_card_no_embedding"] == 1 and stats["pairs_used"] == 1


def test_complete_rows_keep_known_families_with_every_number():
    full = {"n_cards": "23", "n_colors": "2", "n_creatures": "15", "avg_mv": "3",
            "primary_pip_share": "0.6", "n_nonbasic_lands": "1", "score": "1",
            "mean_play_score": "0.1"}
    rows = [{**full, "method": "gen5"}, {**full, "method": "forge-best", "score": "nan"},
            {**full, "method": "forge-best", "avg_mv": ""}, {**full, "method": "other"},
            {**full, "method": "forge-3sub"}]
    assert [r["method"] for r in complete_rows(rows)] == ["gen5", "forge-3sub"]


def _pair(line: int) -> AlignedPair:
    return AlignedPair(line, "M10", ["gate"], ["a", "b", "c", "d"], ["x", "y"], 2.0,
                       [0.1, -0.2, 0.3, 0.0], [0.0, 0.4])


def test_land_count_variants_drop_the_worst_and_add_the_best():
    lists = variants([_pair(0)])
    assert len(lists) == len(VARIANTS)
    assert lists[0] == ["gate", "a", "c", "d"]
    assert lists[1] == ["gate", "a", "b", "c", "d"]
    assert lists[2] == ["gate", "a", "b", "c", "d", "y"]
    vs = VariantScores.of(np.arange(10.0))
    assert list(vs.deltas()) == ["d22", "d24", "d22_rand", "d24_rand"]
    assert vs.delta("v24").tolist() == [1.0, 1.0] and vs.pref.tolist() == [2, 2]


def test_swap_lists_are_seeded_per_deck_line():
    lists, per_deck = swap_lists([_pair(7), _pair(7)], 3)
    assert [(d.base, d.swaps) for d in per_deck] == [(0, [1, 2, 3]), (4, [5, 6, 7])]
    assert lists[1:4] == lists[5:8]


def test_identical_models_agree_fully():
    base = {"m": np.array([1.0, 2.0, 3.0]), "n": np.array([1.0, 2.0, 3.0])}
    d = np.array([[0.1, -0.2, 0.3], [0.2, 0.1, -0.1], [0.0, 0.0, 0.0]])
    out = pair_agreement("m", "n", base, {"m": d, "n": d})
    assert out["n_decks_with_rho"] == 2                  # a constant row has no rho
    assert out["swap_spearman_mean"] == 1.0 and out["top1_swap_agreement"] == 1.0


def test_no_qualifying_set_has_no_spread():
    assert set_spread({}, 30) == {}


def test_blacklist_controls_are_reweighted_to_the_removed_cells():
    rem = [(1, (2, 1), 0.0), (1, (2, 1), 0.2), (1, (5, 0), 0.4)]
    oth = [(0, (2, 1), 1.0), (0, (3, 0), 9.0)]
    mean, cells = matched_control(rem, oth)
    assert mean == 1.0 and [c["mv_bucket"] for c in cells] == [2]
    assert math.isnan(matched_control(rem, [])[0])


def test_labelled_needs_a_win_rate_row_a_column_and_a_label():
    hints = {"a": {"mv": "2"}, "b": {"mv": ""}, "c": {"mv": "3"}, "d": {"mv": "1"}}
    wr = {"a": {"x": 0.5}, "b": {"x": 0.1}, "c": {"x": None}}
    assert [(h["mv"], v) for h, v in labelled(hints, wr, "x", "mv")] == [("2", 0.5)]
