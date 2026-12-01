"""T5's pieces: the corpus means, the input-block and feature-group erasures,
and the per-condition metrics paired against the full model."""

from __future__ import annotations

import numpy as np
from scorer_probes import probe_lib as pl
from scorer_probes import t5_ablation as t5

TEXT = 3


def _bank() -> pl.DeckBank:
    vecs = {"a": np.arange(TEXT + pl.FC, dtype=np.float32),
            "b": np.full(TEXT + pl.FC, 2.0, dtype=np.float32),
            "c": np.full(TEXT + pl.FC, 9.0, dtype=np.float32)}
    bank = pl.DeckBank(vecs.get)
    bank.add(["a", "b"])
    bank.add(["c"])
    bank.add(["a", "b", "a"])
    return bank


def test_corpus_means_vote_once_per_distinct_card_of_the_chosen_decks():
    means = t5.CorpusMeans.of(_bank(), [0, 2], TEXT)
    assert means.n_cards == 2
    expected = (np.arange(TEXT + pl.FC) + 2.0) / 2
    assert np.allclose(means.text, expected[:TEXT]) and np.allclose(means.det, expected[TEXT:])


def test_conditions_erase_their_blocks_and_groups_their_slots():
    bank = _bank()
    means = t5.CorpusMeans.of(bank, [0, 1], TEXT)

    def edited(name, deck=0):
        return t5.Condition(name, means).apply(bank.matrix(deck), deck)

    raw = bank.matrix(0)
    assert np.array_equal(edited("full"), raw)
    text_mean = edited("text_mean")
    assert np.allclose(text_mean[:, :TEXT], means.text)
    assert np.array_equal(text_mean[:, TEXT:], raw[:, TEXT:])
    assert np.allclose(edited("both_mean"), np.concatenate([means.text, means.det]))
    det_mean = edited("det_mean")
    assert np.array_equal(det_mean[:, :TEXT], raw[:, :TEXT])
    land = edited("is_land")
    slot = TEXT + t5.layout.IS_LAND
    assert np.allclose(land[:, slot], means.det[t5.layout.IS_LAND])
    assert np.array_equal(np.delete(land, slot, axis=1), np.delete(raw, slot, axis=1))


def test_text_shuffle_permutes_text_rows_reproducibly_per_deck():
    bank = _bank()
    means = t5.CorpusMeans.of(bank, [2], TEXT)
    shuffled = t5.Condition("text_shuffle", means).apply(bank.matrix(2), 2)
    again = t5.Condition("text_shuffle", means).apply(bank.matrix(2), 2)
    assert np.array_equal(shuffled, again)
    raw = bank.matrix(2)
    assert np.array_equal(shuffled[:, TEXT:], raw[:, TEXT:])
    assert sorted(map(tuple, shuffled[:, :TEXT])) == sorted(map(tuple, raw[:, :TEXT]))


def test_paired_stats_count_flips_and_give_no_se_for_one_match():
    s = t5.paired_stats(np.array([1.0, 0.0, 0.5, 1.0]), np.array([1.0, 1.0, 0.5, 0.0]))
    assert s["d_acc"] == 0.0 and s["flip_rate"] == 0.5
    assert np.isclose(s["paired_se"], np.std([0, -1, 0, 1], ddof=1) / 2) and s["z"] == 0.0
    assert t5.paired_stats(np.array([1.0]), np.array([0.0])) == {
        "d_acc": 1.0, "paired_se": 0.0, "z": 0.0, "flip_rate": 1.0}


def test_condition_metrics_read_each_match_through_the_index():
    index = pl.MatchIndex.of([pl.BankedMatch(0, 1, "x"), pl.BankedMatch(1, 2, "y"),
                              pl.BankedMatch(2, 0, "x")])
    full = np.array([3.0, 2.0, 1.0])
    m = t5.condition_metrics(np.array([1.0, 2.0, 1.0]), full, index, ["x", "y", "x"])
    assert m["n_matches"] == 3 and m["acc"] == 0.5 and m["tie_rate"] == 1 / 3
    assert m["per_pair"] == {"x": {"n": 2, "acc": 0.25}, "y": {"n": 1, "acc": 1.0}}
    assert list(m)[-2:] == ["pearson_vs_full", "spearman_vs_full"]
