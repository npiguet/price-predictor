"""C7 — the label-side column the C-series divergence flags are read against.

The counterfactual batteries measure what the *encoder* charges for an
edit. To call a result a divergence we need the matching number from the
labels themselves, computed on the same feature definitions and quoted in
the same label-SD units. This script fits MV/type-controlled weighted
least squares on the labels for every feature the C battery edits:
keywords, the P-T asymmetry, spell-effect phrases, tribes, and type
lines. It also fits the identical regressions on the *predicted* labels,
which separates "the encoder disagrees with the labels" from "the
correlational and counterfactual readings of the same encoder differ".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import wls  # noqa: E402
from probe_lib import effect, with_predictions  # noqa: E402

PHRASES = {
    "destroy target creature.": "ph_destroy_target_creature",
    "exile target creature.": "ph_exile_target_creature",
    "CARDNAME deals N damage to any target.": "ph_damage_any_target",
    "CARDNAME deals N damage to target creature.": "ph_damage_target_creature",
    "target player sacrifices a creature.": "ph_edict",
    "destroy all creatures.": "ph_sweeper",
    "fight": "ph_fight",
    "tap target creature.": "ph_tap_target",
    "counter target spell.": "ph_counterspell",
    "draw a card.": "ph_draw_a_card",
    "draw two cards.": "ph_draw_multi",
    "you gain N life.": "ph_gain_life",
    "+N/+N until end of turn": "ph_pump_eot",
    "create a token": "ph_create_token",
    "add mana": "ph_add_mana",
}


def feature_row(family: str, feature: str, df: pd.DataFrame, is_feature: np.ndarray,
                ctrl: list[np.ndarray], with_pr: bool) -> dict:
    design = pl.FeatureDesign(is_feature, ctrl)
    lab = effect(df, design, "label_sp")
    labpr = (effect(df, design, "label_pr", wcol="w_played_rate")["beta"]
             if with_pr else np.nan)
    return {"family": family, "feature": feature, "n": lab["n"],
            "label_sp": lab["beta"], "label_se": lab["se"],
            "pred_sp": effect(df, design, "pred_sp")["beta"], "label_pr": labpr}


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = with_predictions(paths, pl.load_frame(paths, text=True))
    crea = pl.flag(j, "is_creature")
    power, tough = pl.num(j, "power"), pl.num(j, "toughness")
    rows = []

    # keywords, within creatures with a literal statline
    sub = j[crea & np.isfinite(power) & np.isfinite(tough)].reset_index(drop=True)
    smv = pl.num(sub, "mv", 0)
    sp_, st_ = pl.num(sub, "power"), pl.num(sub, "toughness")
    nkw = pl.num(sub, "kw_count", 0)
    ctrl = [smv, smv ** 2, sp_, st_, nkw]
    for kw, col in cc.KEYWORD_FLAGS.items():
        rows.append(feature_row("keyword", kw, sub, pl.flag(sub, col), ctrl, with_pr=True))

    # spell-effect phrases, within noncreature spells
    spells = j[pl.flag(j, "is_instant") | pl.flag(j, "is_sorcery")].reset_index(drop=True)
    pctrl = pl.mv_controls(spells, instant=True)
    for label, col in PHRASES.items():
        if col in spells.columns:
            rows.append(feature_row("spell effect", label, spells, pl.flag(spells, col), pctrl,
                                    with_pr=True))

    # tribes, within creatures, statline + MV controlled
    tribe = np.array([(cc.sole_tribe(t) or (None, None))[1] for t in sub["text"]])
    for t in cc.TRIBES:
        is_t = tribe == t
        if is_t.sum() >= 15:
            rows.append(feature_row("tribe", t, sub, is_t, ctrl, with_pr=False))

    # type lines
    creatures = j[crea].reset_index(drop=True)
    for label, col in (("artifact creature (vs creature)", "is_artifact"),
                       ("enchantment creature (vs creature)", "is_enchantment")):
        rows.append(feature_row("type", label, creatures, pl.flag(creatures, col),
                                pl.mv_controls(creatures, statline=True), with_pr=False))
    rows.append(feature_row("type", "instant (vs sorcery)", spells,
                            pl.flag(spells, "is_instant"), pl.mv_controls(spells), with_pr=False))

    pd.set_option("display.width", 250)
    pl.write_table(rows, paths.out_dir / "c7_labelside.csv")

    # the P-T asymmetry, label side
    out = {}
    tot = sp_ + st_
    for ycol in ("label_sp", "pred_sp"):
        y = pl.num(sub, ycol)
        w = sub["w_score_play"].to_numpy(float)
        X = np.column_stack([np.ones(len(sub)), sp_ - st_, tot, smv, smv ** 2, nkw])
        m = np.isfinite(tot) & np.isfinite(y) & (w > 0) & (tot >= 4) & (tot <= 8)
        fit = wls(X[m], y[m], w[m])
        out[f"pt_gradient_{ycol}"] = {"beta_per_point_of_P_minus_T": float(fit.beta[1]),
                                      "se": float(fit.se[1]), "n": int(m.sum())}
    # taplands, label side
    lands = j[pl.flag(j, "is_land")].reset_index(drop=True)
    tapped = pl.FeatureDesign(pl.flag(lands, "ph_enters_tapped"), [np.zeros(len(lands))])
    for ycol in ("label_sp", "pred_sp"):
        out[f"tapland_{ycol}"] = effect(lands, tapped, ycol)
    # dies vs etb triggers and the sacrifice-self drawback, label side
    c2 = pl.mv_controls(creatures, statline=True)
    for name, col in (("dies_trigger", "ph_dies_trigger"), ("etb_trigger", "ph_etb"),
                      ("sacrifice_self", "ph_sacrifice_self")):
        for ycol in ("label_sp", "pred_sp"):
            design = pl.FeatureDesign(pl.flag(creatures, col), c2)
            out[f"{name}_{ycol}"] = effect(creatures, design, ycol)

    pl.write_summary(out, paths.out_dir / "c7_labelside.json")


if __name__ == "__main__":
    sys.exit(main())
