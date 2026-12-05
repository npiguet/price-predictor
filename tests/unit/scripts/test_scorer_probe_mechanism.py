"""T6's parts: the PCA truncation, the attention and layer tallies, the
replication and OOD helpers, and the probe selection."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scorer_probes import t6_mechanism as t6
from scorer_probes.t6_mechanism_parts import ood, replication, smoothing
from scorer_probes.t6_mechanism_parts.common import DeckSample, fidelity
from scorer_probes.t6_mechanism_parts.truncation import PcaBasis, smallest_k


def _basis() -> PcaBasis:
    comps = np.eye(3, dtype=np.float32)[[2, 0, 1]]
    return PcaBasis(np.array([1.0, 1.0, 1.0], dtype=np.float32), comps,
                    np.cumsum([0.5, 0.3, 0.2]))


def test_truncation_keeps_the_top_k_directions_and_the_deterministic_block():
    emb = np.array([[3.0, 5.0, 7.0, 9.0]], dtype=np.float32)
    basis = _basis()
    assert basis.truncate(emb, 0, 3).tolist() == [[1.0, 1.0, 1.0, 9.0]]
    assert basis.truncate(emb, 1, 3).tolist() == [[1.0, 1.0, 7.0, 9.0]]
    assert basis.truncate(emb, 2, 3).tolist() == [[3.0, 1.0, 7.0, 9.0]]
    assert basis.truncate(emb, 3, 3).tolist() == emb.tolist()
    assert basis.explained(0) == 0.0 and basis.explained(2) == pytest.approx(0.8)
    assert basis.orthonormality_error() == 0.0


def test_smallest_k_reads_the_rows_in_k_order():
    rows = [{"k": 8, "spearman_vs_full": 0.99}, {"k": 2, "spearman_vs_full": 0.96},
            {"k": 0, "spearman_vs_full": float("nan")}]
    assert smallest_k(rows, 0.95) == 2 and smallest_k(rows, 0.99) == 8
    assert smallest_k(rows, 0.999) is None


def test_fidelity_and_the_sample_head():
    row = fidelity(np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert list(row) == ["pearson_vs_full", "spearman_vs_full", "mean_abs_dscore",
                         "max_abs_dscore", "score_mean", "score_std"]
    assert row["spearman_vs_full"] == 1.0 and row["max_abs_dscore"] == 1.0
    sample = DeckSample([4, 5, 6], np.array([2, 2, 2]), np.array([0.1, 0.2, 0.3]), 9, 0)
    decks, scores = sample.head(2)
    assert decks == [4, 5] and scores.tolist() == [0.1, 0.2]


def test_uniform_attention_has_full_entropy_no_dispersion_and_land_mass_in_proportion():
    # one deck of 4 cards (the last is padding), 1 head, 2 seeds; card 0 is a land
    w = torch.full((1, 1, 2, 4), 0.25)
    mask = torch.tensor([[True, True, True, False]])
    cards = torch.zeros(1, 4, 3 + smoothing.pl.FC)
    cards[0, 0, -smoothing.pl.FC + smoothing.pl.layout.IS_LAND] = 1.0
    tally = smoothing.AttentionTally()
    tally.add(w, cards, mask)
    att = tally.result()
    assert np.allclose(att.entropy, 1.0) and np.allclose(att.cv, 0.0, atol=1e-6)
    assert np.allclose(att.max_ratio, 1.0) and np.allclose(att.land, 1 / 3)
    row = att.seed_land_row(1)
    assert row["land_lift"] == pytest.approx(1.0) and row["nonland_mass"] == pytest.approx(2 / 3)
    assert att.dispersion_row(0)["seed"] == 0


def test_without_a_land_deck_the_lift_is_nan():
    att = smoothing.Attention(*(np.zeros((2, 1, 1)),) * 3, np.zeros((2, 1)), np.zeros(2))
    row = att.seed_land_row(0)
    assert math.isnan(row["land_lift"]) and math.isnan(row["land_mass_land_decks"])


def test_mean_pairwise_cos_ignores_padding_and_single_card_decks():
    x = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                      [[1.0, 0.0], [5.0, 5.0], [5.0, 5.0]]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    got = smoothing.mean_pairwise_cos(x, mask)
    assert got[0] == pytest.approx(1.0) and math.isnan(got[1])
    assert smoothing.mean_norm(x, mask).tolist() == pytest.approx([1.0, 1.0])


def test_pma_weight_capture_restores_the_attention_forward():
    pma = torch.nn.Module()
    pma.attn = torch.nn.MultiheadAttention(4, 2, batch_first=True)
    q = torch.randn(1, 2, 4)
    with smoothing.PmaWeightCapture(pma) as cap:
        pma.attn(q, q, q, need_weights=False)
        assert cap.weights.shape == (1, 2, 2, 2)
    assert "forward" not in vars(pma.attn)


def test_mid_range_and_ood_helpers():
    assert replication.in_mid_range({"shrunk_play_score": 0.05})
    assert not replication.in_mid_range({"shrunk_play_score": None})
    assert not replication.in_mid_range({"shrunk_play_score": 0.2})
    ref = np.array([1.0, 2.0, 2.0, 3.0])
    assert ood.pct_rank(ref, 2.0) == 50.0 and ood.pct_rank(ref, 9.0) == 100.0
    row = ood.family_row("x", np.array([0.0, 4.0]), ref, {"99": 3.0, "1": 1.0})
    assert row["median"] == 2.0 and row["frac_above_p99"] == 0.5 and row["frac_below_p1"] == 0.5
    assert ood.LandPool(["a"] * 22, 30).with_replacement
    assert not ood.LandPool(["a"] * 23, 30).with_replacement


def test_selected_probes_parses_the_list_and_refuses_unknown_names():
    assert t6.selected_probes("all") == t6.ALL_PROBES
    assert t6.selected_probes(" P3, p1 ,") == ["p3", "p1"]
    with pytest.raises(SystemExit, match="p9"):
        t6.selected_probes("p1,p9")
