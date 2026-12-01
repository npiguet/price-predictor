"""The scorer probes' torch-free card store, and the ``post_hoc_slices`` pieces
built on it (deck colours, splash tally, add contexts)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scorer_probes import card_store as cs
from scorer_probes.post_hoc_slices_parts import addrobust, colors, decks

from price_predictor.domain.card_text import ConvertedCardText
from price_predictor.infrastructure.card_filenames import sanitize_card_name
from sealed.domain import card_embedding_layout as layout
from sealed.domain.deterministic_features import parse_deterministic_features

TEXTS = {
    "Shivan Dragon": "name: shivan dragon\nmana cost: {4}{R}{R}\ntypes: creature dragon\n"
                     "power toughness: 5/5\nstatic: flying",
    "Murder": "name: murder\nmana cost: {1}{B}{B}\ntypes: instant\n"
              "spell[1]: destroy target creature.",
    "Boros Guildgate": "name: boros guildgate\ntypes: land gate\n"
                       "activated[1]: {T}: Add {R} or {W}.",
    "Text Only": "name: text only\nmana cost: {W}\ntypes: instant",
}


@pytest.fixture
def store(tmp_path) -> cs.CardStore:
    for i, (name, text) in enumerate(TEXTS.items()):
        stem = sanitize_card_name(name)
        folder = tmp_path / stem[0]
        folder.mkdir(exist_ok=True)
        (folder / f"{stem}.txt").write_text(text, encoding="utf-8")
        if name != "Text Only":
            det = parse_deterministic_features(ConvertedCardText(text))
            emb = np.concatenate([np.full(4, float(i)), det]).astype(np.float32)
            np.savez(folder / f"{stem}.npz", embedding=emb)
    return cs.CardStore(tmp_path)


def test_basics_are_recognised_whatever_their_case():
    assert cs.is_basic("Plains") and cs.is_basic("snow-covered island")
    assert cs.nonbasic(["Forest", "Murder", "Mountain", "Murder"]) == ["Murder", "Murder"]


def test_the_det_block_is_the_embedding_tail():
    emb = np.arange(10 + cs.FC)
    assert cs.det_block(emb).tolist() == list(range(10, 10 + cs.FC))


def test_a_card_is_read_from_its_text(store):
    assert store.card("Shivan Dragon").name == "shivan dragon"
    assert store.card("Not A Card") is None
    assert store.is_land("Boros Guildgate") and not store.is_land("Murder")
    assert not store.is_land("Not A Card")


def test_an_embedded_card_needs_both_files(store):
    card = store.embedded_card("Murder")
    assert card.embedding.shape == (4 + layout.FEATURE_COUNT,)
    assert store.embedded_card("Text Only") is None


def test_pips_come_from_the_deterministic_block(store):
    assert store.pips("Shivan Dragon").tolist() == [0, 0, 0, 2, 0]
    assert store.pips("Text Only") is None


def test_the_class_frame_gives_a_missing_card_the_empty_cards_classes(store):
    names = pd.Series(["Murder", "Not A Card"], index=[7, 3])
    frame = store.class_frame(names)
    assert frame.index.tolist() == [7, 3]
    assert not frame.loc[7, "is_pw"] and frame.loc[3, "tok_len"] == 0


def test_a_deck_counts_the_colours_its_embedded_cards_carry(store):
    assert decks.deck_colours(store, ("Shivan Dragon", "Murder", "Text Only", "Swamp")) == 2


def test_deck_pips_refuses_a_deck_with_an_unembedded_card(store):
    assert colors.DeckPips.of(store, ["Murder", "Text Only"]) is None
    pips = colors.DeckPips.of(store, ["Murder", "Murder", "Shivan Dragon"])
    assert pips.total.tolist() == [0, 0, 4, 2, 0] and pips.n_colors == 2


def _pips(**cards) -> colors.DeckPips:
    per_card = {name: np.array(p, dtype=float) for name, p in cards.items()}
    return colors.DeckPips(per_card, sum(per_card.values()))


def test_the_splash_tally_splits_main_and_off_colour_labels():
    tally = colors.SplashTally({"A": {"shrunk_score_play": 0.1},
                                "B": {"shrunk_score_play": 0.2},
                                "C": {"shrunk_score_play": -0.1},
                                "L": {"shrunk_score_play": 0.5}})
    tally.add("XYZ", _pips(A=[2, 0, 0, 0, 0], B=[0, 3, 0, 0, 0], C=[0, 0, 1, 0, 0],
                           L=[0, 0, 0, 0, 0]))
    group = tally.groups[3]
    assert (group["main"], group["splash"], group["n_splash"]) == ([0.1, 0.2], [-0.1], [1])
    assert tally.census == {3: 1}


def test_five_colour_decks_record_their_set_and_gold_share():
    tally = colors.SplashTally({})
    tally.add("ALA", _pips(G=[1, 1, 0, 0, 0], H=[0, 0, 1, 1, 1]))
    assert tally.sets5 == {"ALA": 1} and tally.gold5 == [1.0]
    assert 4 in tally.groups and tally.groups[4]["n_splash"] == [0]


def test_an_add_context_scores_the_deck_then_each_add():
    probe = SimpleNamespace(embedding=lambda name: np.full(3, float(len(name))))
    ctx = addrobust.AddContext(np.zeros((2, 3)), [(0.3, "ab"), (0.1, "abc")])
    mats = ctx.matrices(probe)
    assert [m.shape for m in mats] == [(2, 3), (3, 3), (3, 3)]
    assert mats[2][-1].tolist() == [3.0, 3.0, 3.0]
    probe.score_matrices = lambda mats: np.array([1.0, 1.5, 0.5, 2.0, 3.0])
    ctx2 = addrobust.AddContext(np.zeros((1, 3)), [(0.2, "a")])
    d, qv = addrobust.add_deltas(probe, [ctx, ctx2])
    assert d.tolist() == [0.5, -0.5, 1.0] and qv.tolist() == [0.3, 0.1, 0.2]


@pytest.mark.parametrize("script", ["label_probe", "make_text_pca", "make_figures"])
def test_the_card_level_scripts_start_without_torch(script):
    scripts = Path(cs.__file__).resolve().parents[1]
    code = (f"import sys; sys.path.insert(0, {str(scripts)!r}); "
            f"import scorer_probes.{script}; print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"
