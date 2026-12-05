"""The helpers the encoder probe scripts share through ``probe_lib`` instead of
importing each other (scripts review Q12): the pairwise scale C1 and C5 fit,
C7's label-side effect, C10's per-label CI, the keyword flags the battery
reads from the card table, and the placebo variants R1c and R2c share (Q45)."""

from __future__ import annotations

import importlib
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS

LABELS = ["a", "b", "c", "d"]


@pytest.fixture
def encoder_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module


def test_fit_scale_recovers_an_additive_scale(encoder_probes):
    scale = encoder_probes("probe_pairwise_scale")
    v = {"a": 0.3, "b": -0.1, "c": 0.0, "d": -0.2}
    pairs = pd.DataFrame([{"from": f, "to": t, "n": 4, "delta": v[t] - v[f]}
                          for f in LABELS for t in LABELS if f != t])
    fitted = scale.fit_scale(pairs, LABELS, "delta")
    assert fitted == pytest.approx(v, abs=1e-9)


def test_scale_from_matrix_skips_a_label_nothing_carries(encoder_probes):
    scale = encoder_probes("probe_pairwise_scale")
    W = np.tile([0.4, 0.1, -0.2, -0.3], (6, 1))
    carriers = scale.CarrierGroups([np.arange(3), np.arange(3, 6), np.array([], int),
                                    np.array([], int)], LABELS)
    assert scale.scale_from_matrix(W, carriers) == pytest.approx([0.4, 0.1, -0.2, -0.3])


def test_bootstrap_scales_resample_every_matrix_alike(encoder_probes):
    scale = encoder_probes("probe_pairwise_scale")
    rng = np.random.default_rng(0)
    W = rng.normal(size=(20, 4))
    carriers = scale.CarrierGroups([np.arange(k * 5, k * 5 + 5) for k in range(4)], LABELS)
    one, doubled = scale.bootstrap_scales([W, 2 * W], carriers, 12, seed=3)
    assert one.shape == (12, 4)
    assert doubled == pytest.approx(2 * one)
    assert scale.bootstrap_scales([W], carriers, 12, seed=3)[0] == pytest.approx(one)


def test_probe_lib_reexports_the_pairwise_scale(encoder_probes):
    pl, scale = encoder_probes("probe_lib"), encoder_probes("probe_pairwise_scale")
    assert pl.fit_scale is scale.fit_scale and pl.CarrierGroups is scale.CarrierGroups


def test_label_ci_brackets_the_mean_under_the_given_keys(encoder_probes):
    pl = encoder_probes("probe_lib")
    values = np.random.default_rng(1).normal(0.5, 1.0, 400)
    ci = pl.label_ci(values, "lo", "hi")
    assert list(ci) == ["lo", "hi"]
    assert ci["lo"] < values.mean() < ci["hi"]
    assert pl.label_ci(values, "lo", "hi") == ci


def _effect_frame(n: int = 200):
    rng = np.random.default_rng(2)
    feature = rng.random(n) < 0.3
    control = rng.normal(size=n)
    frame = pd.DataFrame({"y": 0.25 * feature + 0.5 * control,
                          "w_play_score": rng.uniform(0.5, 1.5, n),
                          "w_zero": np.zeros(n)})
    return frame, feature, control


def test_effect_recovers_the_feature_coefficient(encoder_probes):
    pl = encoder_probes("probe_lib")
    frame, feature, control = _effect_frame()
    fit = pl.effect(frame, pl.FeatureDesign(feature, [control]), "y")
    assert fit["n"] == feature.sum()
    assert fit["beta"] == pytest.approx(0.25)


def test_effect_is_nan_without_ten_feature_rows_of_positive_weight(encoder_probes):
    pl = encoder_probes("probe_lib")
    frame, feature, control = _effect_frame()
    fit = pl.effect(frame, pl.FeatureDesign(feature, [control]), "y", wcol="w_zero")
    assert fit["n"] == 0 and np.isnan(fit["beta"]) and np.isnan(fit["se"])


def test_every_substituted_keyword_reads_a_card_table_flag(encoder_probes):
    cc, vocabulary = encoder_probes("c_common"), encoder_probes("probe_vocabulary")
    assert list(cc.KEYWORD_FLAGS) == list(cc.SUBSTITUTED_KEYWORDS)
    assert set(cc.KEYWORD_FLAGS.values()) <= set(vocabulary.KW_COL.values())
    assert cc.KEYWORD_FLAGS["ward {2}"] == "kw_ward"


def test_placebo_variants_keep_the_card_and_name_each_applicable_edit(encoder_probes):
    pl = encoder_probes("probe_lib")
    text = ("mana cost: {1}{G}\ntypes: creature bear\npower toughness: 2/2\n"
            "static: vigilance\nstatic: trample")
    base = pl.Variant("b_removal", 7, "base", text)

    variants = pl.placebo_variants(base, Counter({"bear": 3, "elf": 3}), prefix="null_")

    assert [v.variant for v in variants] == [
        "null_swap_static", "null_subtype_swap", "null_swap_ability_lines"]
    assert {(v.family, v.row) for v in variants} == {("b_removal", 7)}
    assert "types: creature elf" in variants[1].text
    assert pl.placebo_variants(base, Counter())[0].variant == "swap_static"
    assert len(pl.placebo_variants(base, Counter())) == 2
