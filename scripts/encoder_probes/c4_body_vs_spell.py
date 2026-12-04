"""C4 (R14) — body vs spell, on matched synthetic shells.

The same effect text E is placed on (a) a sorcery, (a') an instant,
(b) a 2/2 creature's enter-the-battlefield trigger (worded as the converter
words a creature's own trigger: a spell's "CARDNAME deals" is "it deals"
there), against (c) the bare 2/2 creature and (d) a do-nothing sorcery
("you gain 1 life."). Cost and colour are held fixed across every arm of
an effect, so (b)-(a) is the body premium and (b)-(c) / (a)-(d) are the
effect's marginal on each chassis.

These shells are synthetic, so this is a **mechanism probe**: it is gated
by the manifold distance, its nearest real neighbours are reported, and
it is anchored by MV-matched real-card class means computed from the join
table plus the grounding feature flags.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci  # noqa: E402
from probe_lib import with_predictions  # noqa: E402

# (effect text, colour pip) — colour is held fixed across every arm.
EFFECTS: list[tuple[str, str]] = [
    ("create a 1/1 white soldier creature token.", "W"),
    ("create two 1/1 white soldier creature tokens.", "W"),
    ("you gain 3 life.", "W"),
    ("you gain 7 life.", "W"),
    ("draw a card.", "U"),
    ("draw two cards.", "U"),
    ("scry 2.", "U"),
    ("return target creature to its owner's hand.", "U"),
    ("destroy target artifact.", "G"),
    ("search your library for a basic land card, put it onto the battlefield tapped, "
     "then shuffle.", "G"),
    ("put a +1/+1 counter on target creature.", "G"),
    ("target creature gets +2/+2 until end of turn.", "G"),
    ("each opponent loses 2 life.", "B"),
    ("target player discards a card.", "B"),
    ("destroy target creature.", "B"),
    ("CARDNAME deals 2 damage to any target.", "R"),
    ("CARDNAME deals 4 damage to target creature.", "R"),
    ("target creature gains haste until end of turn.", "R"),
]
CONTROL_EFFECT = "you gain 1 life."
GENERICS = ["2", "4"]

# The converted text of each shell kind (name line stripped, as the encoder
# reads it), with its cost and effect left open.
SHELLS = {
    "sorcery": "mana cost: {cost}\ntypes: sorcery\nspell[1]: {effect}",
    "instant": "mana cost: {cost}\ntypes: instant\nspell[1]: {effect}",
    "creature_etb": ("mana cost: {cost}\ntypes: creature human soldier\n"
                     "power toughness: 2/2\ntriggered: when CARDNAME enters, {trigger}"),
    "creature_bare": ("mana cost: {cost}\ntypes: creature human soldier\n"
                      "power toughness: 2/2"),
}
KINDS = list(SHELLS)

# The mana-rock vs mana-dork case: each shell's converted text by its label.
ROCK_SHELLS = {
    "artifact rock {2}": "mana cost: {2}\ntypes: artifact\nactivated[1]: {T}: add {C}.",
    "artifact creature rock {2} 1/1": ("mana cost: {2}\ntypes: artifact creature construct\n"
                                       "power toughness: 1/1\nactivated[1]: {T}: add {C}."),
    "creature dork {2} 1/1": ("mana cost: {2}\ntypes: creature elf druid\n"
                              "power toughness: 1/1\nactivated[1]: {T}: add {C}."),
    "creature dork colour {2} 1/1": ("mana cost: {2}\ntypes: creature elf druid\n"
                                     "power toughness: 1/1\nactivated[1]: {T}: add {G}."),
    "bare creature {2} 1/1": ("mana cost: {2}\ntypes: creature elf druid\n"
                              "power toughness: 1/1"),
    "bare artifact {2}": "mana cost: {2}\ntypes: artifact",
    "ramp sorcery {2}": ("mana cost: {2}\ntypes: sorcery\nspell[1]: search your library "
                         "for a basic land card, put it onto the battlefield tapped, "
                         "then shuffle."),
    "enchantment rock {2}": ("mana cost: {2}\ntypes: enchantment\n"
                             "activated[1]: {T}: add {C}."),
}
ANCHOR_MV = (1, 4)  # the mana values the real-card anchors are matched over
MIN_ANCHOR_CARDS = 10


def trigger_effect(effect: str) -> str:
    """``effect`` as a creature's own enters trigger words it: the converter
    writes a spell's ``CARDNAME deals`` as ``it deals`` there (Flametongue
    Kavu; 123 gen-3 enters-trigger lines open with ``it deals``, none with
    ``CARDNAME deals``)."""
    return re.sub(r"^CARDNAME deals", "it deals", effect)


def shell(kind: str, cost: str, effect: str) -> str:
    """The converted text of a ``kind`` shell at ``cost`` doing ``effect``."""
    return SHELLS[kind].format(cost=cost, effect=effect, trigger=trigger_effect(effect))


def shell_texts() -> tuple[list[str], list[dict]]:
    """Every effect (and the control) on every kind at every generic, with
    each text's ``(generic, effect, colour, kind)``."""
    texts, meta = [], []
    for gen in GENERICS:
        for effect, colour in EFFECTS + [(CONTROL_EFFECT, "W")]:
            cost = f"{{{gen}}}{{{colour}}}"
            texts += [shell(kind, cost, effect) for kind in KINDS]
            meta += [{"generic": gen, "effect": effect, "colour": colour, "kind": kind}
                     for kind in KINDS]
    return texts, meta


def read_shells(paths: pl.EncoderPaths, keys: list[str]) -> tuple[pl.Scored, pd.DataFrame]:
    """Every shell scored, and one row per shell with its reads and nearest card."""
    texts, meta = shell_texts()
    shells = pl.score_texts(paths, texts)
    m = pd.DataFrame(meta)
    m["play_score"] = shells.sp
    m["played_rate"] = shells.pr
    m["dist"] = shells.dist
    m["nearest"] = [keys[i] for i in shells.nearest]
    return shells, m


@dataclass(frozen=True)
class ShellPivots:
    """The shell reads by ``(generic, effect)`` row and kind column."""

    sp: pd.DataFrame
    pr: pd.DataFrame
    dist: pd.DataFrame

    @classmethod
    def of(cls, m: pd.DataFrame) -> ShellPivots:
        pivot = partial(m.pivot_table, index=["generic", "effect"], columns="kind")
        return cls(pivot(values="play_score"), pivot(values="played_rate"),
                   pivot(values="dist"))

    def premium_row(self, gen: str, effect: str) -> dict:
        """One effect's body premium and marginals at one generic."""
        ctrl = self.sp.loc[(gen, CONTROL_EFFECT)]
        r = self.sp.loc[(gen, effect)]
        rpr = self.pr.loc[(gen, effect)]
        return {
            "generic": gen, "effect": effect,
            "body_premium_etb_minus_sorcery": r["creature_etb"] - r["sorcery"],
            "effect_on_body_etb_minus_bare": r["creature_etb"] - r["creature_bare"],
            "effect_on_spell_vs_control": r["sorcery"] - ctrl["sorcery"],
            "instant_minus_sorcery": r["instant"] - r["sorcery"],
            "sorcery_sp": r["sorcery"], "etb_sp": r["creature_etb"],
            "bare_sp": r["creature_bare"],
            "body_premium_pr": rpr["creature_etb"] - rpr["sorcery"],
            "max_dist": float(self.dist.loc[(gen, effect)].max()),
        }


def body_premium(m: pd.DataFrame) -> pd.DataFrame:
    """Every effect's premium row at every generic."""
    pivots = ShellPivots.of(m)
    return pd.DataFrame([pivots.premium_row(gen, effect)
                         for gen in GENERICS for effect, _ in EFFECTS])


def premium_by_effect(bp: pd.DataFrame) -> pd.DataFrame:
    """The premium and marginals per effect, averaged over the generics."""
    return bp.groupby("effect")[[
        "body_premium_etb_minus_sorcery", "effect_on_body_etb_minus_bare",
        "effect_on_spell_vs_control", "instant_minus_sorcery",
    ]].mean().reset_index().sort_values(
        "body_premium_etb_minus_sorcery", ascending=False)


def premium_summary(bp: pd.DataFrame, shells: pl.Scored, m: pd.DataFrame) -> dict:
    """The body premium and instant-minus-sorcery with their CIs, and how far
    the shells sit from the real cards."""
    v = bp["body_premium_etb_minus_sorcery"].to_numpy()
    vi = bp["instant_minus_sorcery"].to_numpy()
    return {
        "body_premium_mean_sd": float(v.mean()),
        "body_premium_ci": list(bootstrap_ci(v, Resample(seed=7))),
        "body_premium_frac_pos": float((v > 0).mean()),
        "instant_minus_sorcery_mean_sd": float(vi.mean()),
        "instant_minus_sorcery_ci": list(bootstrap_ci(vi, Resample(seed=7))),
        "shell_dist_p50": float(np.median(shells.dist)),
        "shell_dist_p95": float(np.quantile(shells.dist, 0.95)),
        "shell_off_manifold": float(shells.off.mean()),
        "nearest_examples": m.sample(8, random_state=1)[
            ["kind", "effect", "dist", "nearest"]].to_dict("records"),
    }


def rock_dork_table(paths: pl.EncoderPaths, keys: list[str]) -> pd.DataFrame:
    """Each rock/dork shell's reads and nearest real card."""
    rocks = pl.score_texts(paths, list(ROCK_SHELLS.values()))
    return pd.DataFrame({
        "shell": list(ROCK_SHELLS),
        "play_score_sd": rocks.sp,
        "played_rate_sd": rocks.pr,
        "dist": rocks.dist,
        "nearest": [keys[i] for i in rocks.nearest],
    })


def anchor_classes(j: pd.DataFrame) -> dict[str, np.ndarray]:
    """The real-card classes the shells are anchored by, as row masks."""
    f = partial(pl.flag, j)
    return {
        "mana rock (noncreature nonland artifact, {T}: add mana)": f("mana_rock"),
        "mana dork (creature, add mana)": f("ph_add_mana") & f("is_creature"),
        "ramp sorcery (search basic land)": f("ph_search_basic_land") & ~f("is_creature"),
        "token creature (creature that makes tokens)": f("ph_create_token") & f("is_creature"),
        "token spell (noncreature token maker)": f("ph_create_token") & ~f("is_creature"),
        "vanilla creature": f("vanilla"),
        "all creatures": f("is_creature"),
        "all noncreature spells": f("is_instant") | f("is_sorcery"),
        "corpus": np.ones(len(j), dtype=bool),
    }


def class_anchors(j: pd.DataFrame) -> list[dict]:
    """Each class's mean prediction and label within the anchor MV band, for
    a class with at least ``MIN_ANCHOR_CARDS`` cards there."""
    mv = pl.num(j, "mv")
    band = (mv >= ANCHOR_MV[0]) & (mv <= ANCHOR_MV[1])
    crows = []
    for name, mask in anchor_classes(j).items():
        sub = j[mask & band]
        if len(sub) < MIN_ANCHOR_CARDS:
            continue
        crows.append({"class": name, "n": len(sub), "mean_mv": float(mv[mask & band].mean()),
                      "pred_sp": float(sub["pred_sp"].mean()),
                      "label_sp": float(sub["label_sp"].mean()),
                      "pred_pr": float(sub["pred_pr"].mean())})
    return crows


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = pl.load_frame(paths)
    keys = pl.reference_cloud(paths)[0]

    shells, m = read_shells(paths, keys)
    m.to_csv(paths.out_dir / "c4_shells.csv", index=False)
    bp = body_premium(m)
    bp.to_csv(paths.out_dir / "c4_body_premium.csv", index=False)
    pl.write_table(premium_by_effect(bp), paths.out_dir / "c4_body_premium_agg.csv")
    out = premium_summary(bp, shells, m)

    pl.write_table(rock_dork_table(paths, keys), paths.out_dir / "c4_rock_dork.csv")

    # real-card class anchors, MV-matched
    crows = class_anchors(with_predictions(paths, j))
    print(f"[anchors] MV {ANCHOR_MV[0]}-{ANCHOR_MV[1]}")
    pl.write_table(crows, paths.out_dir / "c4_class_anchors.csv")

    pl.write_summary(out, paths.out_dir / "c4_summary.json")


if __name__ == "__main__":
    sys.exit(main())
