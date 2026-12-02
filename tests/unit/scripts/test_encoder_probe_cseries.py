"""The pieces the encoder's C battery is built from (scripts review Q47):
``CardCorpus``'s card classes and plain-cost masks, C12's on-curve sweep and
real-cell count, C11's ladder bases and groups, C9's keyword arms and pair
interaction, C7's feature rows, and C4's shells."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS

BEAR = "mana cost: {1}{G}\ntypes: creature bear\npower toughness: 2/2"
ELF = ("mana cost: {G}\ntypes: creature elf druid\npower toughness: 1/1\n"
       "activated[1]: {T}: add {G}.")
SHOCK = "mana cost: {R}\ntypes: instant\nspell[1]: CARDNAME deals 2 damage to any target."
ROCK = "mana cost: {2}\ntypes: artifact\nactivated[1]: {T}: add {C}."
DUAL = "mana cost: {1}{W}{U}\ntypes: enchantment\nstatic: flying"
STARRY = "mana cost: {X}{G}\ntypes: creature beast\npower toughness: */*"


@pytest.fixture
def encoder_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module


def _corpus(cc, cards):
    """A corpus of ``(text, power and toughness, is_creature)`` cards."""
    texts, pt, creature = zip(*cards)
    return cc.CardCorpus.of(pd.DataFrame({
        "text": texts, "is_creature": creature, "power": pt, "toughness": pt,
        "kw_count": [0] * len(texts)}))


@pytest.fixture
def corpus(encoder_probes):
    cc = encoder_probes("c_common")
    return _corpus(cc, [(BEAR, 2, True), (ELF, 1, True), (SHOCK, None, False),
                        (ROCK, None, False), (DUAL, None, False), (STARRY, "*", True)])


def test_card_class_takes_the_first_class_that_fits(encoder_probes, corpus):
    cc = encoder_probes("c_common")
    assert list(corpus.card_class) == [
        cc.CardClass.VANILLA_CREATURE, cc.CardClass.CREATURE_WITH_TEXT,
        cc.CardClass.NONCREATURE_SPELL, cc.CardClass.OTHER_PERMANENT,
        cc.CardClass.OTHER_PERMANENT, cc.CardClass.CREATURE_WITH_TEXT]


def test_plain_cost_masks_and_first_colour(encoder_probes, corpus):
    cc = encoder_probes("c_common")
    assert list(corpus.has_plain_cost) == [True, True, True, True, True, False]
    assert list(corpus.has_pip) == [True, True, True, False, True, False]
    assert list(corpus.has_statline) == [True, True, False, False, False, False]
    assert corpus.parsed_cost[4] == (1, "{W}{U}")
    assert corpus.parsed_cost[4].first_colour == "W"
    assert cc.parse_cost("{3}") == cc.PlainCost(generic=3, pips="")


def test_c11_bases_hold_one_pip_and_a_generic_two_to_six(encoder_probes):
    cc, c11 = encoder_probes("c_common"), encoder_probes("c11_pip_ladder")
    costs = ["{2}{G}", "{6}{R}", "{1}{G}", "{7}{G}", "{2}{G}{G}", "{4}"]
    C = _corpus(cc, [(f"mana cost: {c}\ntypes: sorcery", None, False) for c in costs])
    assert list(c11.single_pip_bases(C)) == [True, True, False, False, False, False]


def test_c11_groups_each_class_each_colour_then_all(encoder_probes):
    cc, c11 = encoder_probes("c_common"), encoder_probes("c11_pip_ladder")
    cls = np.array([cc.CardClass.VANILLA_CREATURE.value, cc.CardClass.OTHER_PERMANENT.value])
    groups = c11.ladder_groups(cls, np.array(["G", "W"]))
    assert [(c, col, list(m)) for c, col, m in groups][:2] == [
        ("vanilla creature", "all", [True, False]), ("creature with text", "all", [False, False])]
    assert [(c, col) for c, col, _ in groups[4:]] == [
        ("all", m) for m in "WUBRG"] + [("all", "all")]
    assert list(groups[-1][2]) == [True, True]


def test_c12_sweeps_statline_then_cost_keeping_one_pip(encoder_probes):
    c12 = encoder_probes("c12_on_curve")
    texts = c12.sweep_texts(BEAR, "G")
    assert len(texts) == len(c12.POWERS) * len(c12.TOUGHS) * len(c12.GENERIC)
    assert texts[0] == "mana cost: {G}\ntypes: creature bear\npower toughness: 0/1"
    assert texts[1] == "mana cost: {1}{G}\ntypes: creature bear\npower toughness: 0/1"
    assert texts[len(c12.GENERIC)].endswith("power toughness: 0/2")


def test_c12_counts_real_vanilla_cells_by_statline_and_mana_value(encoder_probes):
    cc, c12 = encoder_probes("c_common"), encoder_probes("c12_on_curve")
    C = _corpus(cc, [(BEAR, 2, True), (BEAR, 2, True), (ELF, 1, True), (STARRY, None, True)])
    assert c12.real_cells(C, np.array([2.0, 2.0, 1.0, 1.0])) == {(2, 2, 2): 2}


def _pair_reads(c9, pl):
    pairs = c9.keyword_pairs()
    arms = c9.keyword_arms(pairs)
    column = {arm: i for i, arm in enumerate(arms)}
    # additive keyword values plus a +1 bonus for flying with trample in either order
    value = {k: 0.1 * i for i, k in enumerate(c9.KEYWORDS)} | {c9.CONTROL: 0.0}
    sp = np.array([[value[a] + value[b] + (1.0 if {a, b} == {"flying", "trample"} else 0.0)
                    for a, b in arms]] * 3)
    zeros = np.zeros_like(sp)
    return pairs, arms, c9.PairReads(pl.Scored(sp, zeros, zeros, zeros), column)


def test_c9_encodes_every_pair_in_both_orders_beside_the_singles(encoder_probes):
    c9, pl = encoder_probes("c9_kw_pairs"), encoder_probes("probe_lib")
    pairs, arms, _ = _pair_reads(c9, pl)
    n = len(c9.KEYWORDS)
    assert len(pairs) == n * (n - 1) // 2
    assert len(arms) == 1 + 2 * n + 2 * len(pairs) == len(set(arms))


def test_c9_interaction_cancels_additive_values(encoder_probes):
    c9, pl = encoder_probes("c9_kw_pairs"), encoder_probes("probe_lib")
    _, _, reads = _pair_reads(c9, pl)
    assert reads.interaction("flying", "trample") == pytest.approx([1.0] * 3)
    assert reads.interaction("haste", "reach") == pytest.approx([0.0] * 3)
    row = reads.pair_row("flying", "trample")
    assert row["interaction_sd"] == pytest.approx(1.0) and row["order_gap_sd"] == 0.0
    assert row["n"] == 3 and row["frac_pos"] == 1.0


def test_c7_feature_row_reads_labels_and_predictions(encoder_probes):
    c7 = encoder_probes("c7_labelside")
    rng = np.random.default_rng(0)
    n = 200
    feature = np.arange(n) % 4 == 0
    control = rng.normal(size=n)
    df = pd.DataFrame({"label_sp": 0.5 * feature + control, "pred_sp": 0.2 * feature,
                       "label_pr": 0.3 * feature, "w_score_play": np.ones(n),
                       "w_played_rate": np.ones(n)})
    spec = c7.FeatureSpec("keyword", "flying", feature, [control])

    row = c7.feature_row(spec, df, with_pr=True)

    assert (row["family"], row["feature"], row["n"]) == ("keyword", "flying", 50)
    assert row["label_sp"] == pytest.approx(0.5)
    assert row["pred_sp"] == pytest.approx(0.2) and row["label_pr"] == pytest.approx(0.3)
    assert np.isnan(c7.feature_row(spec, df, with_pr=False)["label_pr"])


def test_c4_writes_every_effect_on_every_kind_at_every_generic(encoder_probes):
    c4 = encoder_probes("c4_body_vs_spell")
    texts, meta = c4.shell_texts()
    assert len(texts) == len(meta) == len(c4.GENERICS) * (len(c4.EFFECTS) + 1) * len(c4.KINDS)
    assert meta[0] == {"generic": "2", "effect": c4.EFFECTS[0][0], "colour": "W",
                       "kind": "sorcery"}
    assert texts[0] == ("mana cost: {2}{W}\ntypes: sorcery\n"
                        "spell[1]: create a 1/1 white soldier creature token.")
