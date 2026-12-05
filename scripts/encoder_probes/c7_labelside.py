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
from dataclasses import dataclass
from functools import cached_property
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
CREATURE_TYPES = (("artifact creature (vs creature)", "is_artifact"),
                  ("enchantment creature (vs creature)", "is_enchantment"))
TRIGGERS = (("dies_trigger", "ph_dies_trigger"), ("etb_trigger", "ph_etb"),
            ("sacrifice_self", "ph_sacrifice_self"))
Y_COLUMNS = ("label_sp", "pred_sp")
MIN_TRIBE_CARDS = 15
PT_TOTAL_RANGE = (4, 8)  # the statline totals the P-T gradient is fitted over


@dataclass(frozen=True)
class FeatureSpec:
    """One feature of the label-side table: its family and name, the rows
    that carry it, and the controls its effect is fitted over."""

    family: str
    feature: str
    mask: np.ndarray
    controls: list[np.ndarray]


def feature_row(spec: FeatureSpec, df: pd.DataFrame, with_pr: bool) -> dict:
    """The feature's effect on the labels and on the predictions over ``df``;
    ``with_pr`` adds its played-rate label effect."""
    design = pl.FeatureDesign(spec.mask, spec.controls)
    lab = effect(df, design, "label_sp")
    labpr = (effect(df, design, "label_pr", wcol="w_played_rate")["beta"]
             if with_pr else np.nan)
    return {"family": spec.family, "feature": spec.feature, "n": lab["n"],
            "label_sp": lab["beta"], "label_se": lab["se"],
            "pred_sp": effect(df, design, "pred_sp")["beta"], "label_pr": labpr}


@dataclass(frozen=True)
class LabelFrames:
    """The card subsets the features are fitted within: creatures with a
    literal statline (``statlined``), every creature, and the instants and
    sorceries."""

    j: pd.DataFrame

    @cached_property
    def creature(self) -> np.ndarray:
        return pl.flag(self.j, "is_creature")

    @cached_property
    def statlined(self) -> pd.DataFrame:
        power, tough = pl.num(self.j, "power"), pl.num(self.j, "toughness")
        return self.j[self.creature & np.isfinite(power) & np.isfinite(tough)].reset_index(
            drop=True)

    @cached_property
    def creatures(self) -> pd.DataFrame:
        return self.j[self.creature].reset_index(drop=True)

    @cached_property
    def spells(self) -> pd.DataFrame:
        return self.j[pl.flag(self.j, "is_instant")
                      | pl.flag(self.j, "is_sorcery")].reset_index(drop=True)

    @cached_property
    def statline_controls(self) -> list[np.ndarray]:
        """MV, MV², power, toughness and the keyword count of ``statlined``."""
        sub = self.statlined
        smv = pl.num(sub, "mv", 0)
        return [smv, smv ** 2, pl.num(sub, "power"), pl.num(sub, "toughness"),
                pl.num(sub, "kw_count", 0)]


def keyword_rows(F: LabelFrames) -> list[dict]:
    """Each substituted keyword, within creatures with a literal statline."""
    sub = F.statlined
    return [feature_row(FeatureSpec("keyword", kw, pl.flag(sub, col), F.statline_controls),
                        sub, with_pr=True)
            for kw, col in cc.KEYWORD_FLAGS.items()]


def phrase_rows(F: LabelFrames) -> list[dict]:
    """Each spell-effect phrase the card table flags, within noncreature spells."""
    spells = F.spells
    pctrl = pl.mv_controls(spells, instant=True)
    return [feature_row(FeatureSpec("spell effect", label, pl.flag(spells, col), pctrl),
                        spells, with_pr=True)
            for label, col in PHRASES.items() if col in spells.columns]


def tribe_rows(F: LabelFrames) -> list[dict]:
    """Each tribe with enough sole-tribe creatures, statline and MV controlled."""
    sub = F.statlined
    tribe = np.array([(cc.sole_tribe(t) or (None, None))[1] for t in sub["text"]])
    masks = ((t, tribe == t) for t in cc.TRIBES)
    return [feature_row(FeatureSpec("tribe", t, is_t, F.statline_controls), sub,
                        with_pr=False)
            for t, is_t in masks if is_t.sum() >= MIN_TRIBE_CARDS]


def type_rows(F: LabelFrames) -> list[dict]:
    """Artifact and enchantment creatures against creatures, instants against
    sorceries."""
    creatures, spells = F.creatures, F.spells
    rows = [feature_row(FeatureSpec("type", label, pl.flag(creatures, col),
                                    pl.mv_controls(creatures, statline=True)),
                        creatures, with_pr=False)
            for label, col in CREATURE_TYPES]
    rows.append(feature_row(FeatureSpec("type", "instant (vs sorcery)",
                                        pl.flag(spells, "is_instant"), pl.mv_controls(spells)),
                            spells, with_pr=False))
    return rows


def pt_gradient(F: LabelFrames, ycol: str) -> dict:
    """The label-side P-T asymmetry: the slope per point of P minus T at a
    fixed statline total, MV and keyword count."""
    sub = F.statlined
    smv, _, power, tough, nkw = F.statline_controls
    tot = power + tough
    y = pl.num(sub, ycol)
    w = sub["w_play_score"].to_numpy(float)
    X = np.column_stack([np.ones(len(sub)), power - tough, tot, smv, smv ** 2, nkw])
    lo, hi = PT_TOTAL_RANGE
    m = np.isfinite(tot) & np.isfinite(y) & (w > 0) & (tot >= lo) & (tot <= hi)
    fit = wls(X[m], y[m], w[m])
    return {"beta_per_point_of_P_minus_T": float(fit.beta[1]),
            "se": float(fit.se[1]), "n": int(m.sum())}


def summary(F: LabelFrames) -> dict:
    """The P-T asymmetry, the taplands, and the dies/ETB triggers and the
    sacrifice-self drawback, each on the labels and on the predictions."""
    out = {f"pt_gradient_{ycol}": pt_gradient(F, ycol) for ycol in Y_COLUMNS}
    lands = F.j[pl.flag(F.j, "is_land")].reset_index(drop=True)
    tapped = pl.FeatureDesign(pl.flag(lands, "ph_enters_tapped"), [np.zeros(len(lands))])
    out.update({f"tapland_{ycol}": effect(lands, tapped, ycol) for ycol in Y_COLUMNS})
    creatures = F.creatures
    c2 = pl.mv_controls(creatures, statline=True)
    for name, col in TRIGGERS:
        design = pl.FeatureDesign(pl.flag(creatures, col), c2)
        out.update({f"{name}_{ycol}": effect(creatures, design, ycol) for ycol in Y_COLUMNS})
    return out


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    F = LabelFrames(with_predictions(paths, pl.load_frame(paths, text=True)))
    rows = keyword_rows(F) + phrase_rows(F) + tribe_rows(F) + type_rows(F)

    pd.set_option("display.width", 250)
    pl.write_table(rows, paths.out_dir / "c7_labelside.csv")
    pl.write_summary(summary(F), paths.out_dir / "c7_labelside.json")


if __name__ == "__main__":
    sys.exit(main())
