"""C5 (R16) — types and flavour, all as within-line token substitutions.

(i)   the tribal-noun pairwise matrix, reduced to an additive tribal scale
      the same way C1 reduces the keyword matrix;
(ii)  type-line swaps: instant <-> sorcery, creature -> artifact creature
      (mechanism demos — the type token is the only thing that moves);
(iii) taplands: ``tapped -> untapped`` inside the replacement line (clean),
      alongside deleting the line outright (the real-card form, which
      carries the line-deletion artifact).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci  # noqa: E402
from c1_keywords import CarrierGroups, bootstrap_scales, fit_scale  # noqa: E402

MAX_PER_TRIBE = 250
TAPPED = "replacement: CARDNAME enters tapped."


@dataclass(frozen=True)
class TypeSwap:
    """One type-line edit: ``old`` replaced by ``new`` on the cards a mask picks."""

    old: str
    new: str
    label: str


def _swap_tribe(text: str, found: tuple[int, str], new: str) -> str:
    i, old = found
    words = cc.type_words(cc.lines(text)[i])
    return cc.replace_in_line(text, i,
                              "types: " + " ".join(new if w == old else w for w in words))


def _tribal_bases(C: cc.CardCorpus, info: list, rng: np.random.Generator):
    """The sampled sole-tribe creatures, their tribe, and the tribes with enough carriers."""
    tribe = np.array([v[1] if v else "" for v in info])
    base = np.concatenate([
        cc.sample_rows(tribe == t, MAX_PER_TRIBE, rng)
        for t in cc.TRIBES if (tribe == t).sum() >= 15])
    own = tribe[base]
    present = [t for t in cc.TRIBES if (own == t).sum() >= 15]
    print(f"[C5] tribal base {len(base)} over {len(present)} tribes: {present}",
          flush=True)
    return base, own, present


def _tribe_pairs(T: pl.Scored, groups: list[np.ndarray], present: list[str]) -> pd.DataFrame:
    prs = []
    for gi, t in enumerate(present):
        sel = groups[gi]
        for gj, tp in enumerate(present):
            if gi == gj:
                continue
            prs.append({"from": t, "to": tp, "n": len(sel),
                        "delta_sp": float((T.sp[sel, gj] - T.sp[sel, gi]).mean()),
                        "delta_pr": float((T.pr[sel, gj] - T.pr[sel, gi]).mean())})
    return pd.DataFrame(prs)


def _headline_directions(T: pl.Scored, groups: list[np.ndarray],
                         present: list[str]) -> dict:
    """The headline tribe-to-tribe directions, measured directly."""
    out = {}
    for a, b in (("dragon", "lizard"), ("angel", "bird"), ("dragon", "human"),
                 ("human", "dragon"), ("angel", "human"), ("wall", "human")):
        if a not in present or b not in present:
            continue
        sel = groups[present.index(a)]
        d = T.sp[sel, present.index(b)] - T.sp[sel, present.index(a)]
        out[f"{a}->{b}"] = {"n": int(len(sel)), "mean_sd": float(d.mean()),
                            "ci": list(bootstrap_ci(d, Resample(seed=7))),
                            "frac_neg": float((d < 0).mean())}
    return out


def _tribal_scale(paths: pl.EncoderPaths, C: cc.CardCorpus, rng: np.random.Generator) -> dict:
    """(i) tribal pairwise matrix and its additive scale."""
    stripped = C.text
    info = [cc.sole_tribe(s) if c else None for s, c in zip(stripped, C.is_creature)]
    base, own, present = _tribal_bases(C, info, rng)
    T = pl.score_arms(paths, base, present, lambda r, new: _swap_tribe(stripped[r], info[r], new))
    groups = [np.flatnonzero(own == t) for t in present]

    pairs = _tribe_pairs(T, groups, present)
    pairs.to_csv(paths.out_dir / "c5_tribe_pairwise.csv", index=False)
    scale = fit_scale(pairs, present, "delta_sp")
    scale_pr = fit_scale(pairs, present, "delta_pr")
    (boot,) = bootstrap_scales([T.sp], CarrierGroups(groups, present), 400, seed=17)

    freq = pl.subtype_frequencies(paths.cards_path, paths.subtype_cache)
    tri = pd.DataFrame({
        "tribe": present,
        "n_carriers": [len(g) for g in groups],
        "corpus_freq": [freq.get(t, 0) for t in present],
        "value_sp": [scale[t] for t in present],
        "ci_lo": np.quantile(boot, 0.025, axis=0),
        "ci_hi": np.quantile(boot, 0.975, axis=0),
        "value_pr": [scale_pr[t] for t in present],
    }).sort_values("value_sp", ascending=False)
    pl.write_table(tri, paths.out_dir / "c5_tribe_scale.csv")
    return {"tribe_off_manifold": float(T.off.mean()),
            "tribe_spread_sd": float(tri["value_sp"].max() - tri["value_sp"].min()),
            **_headline_directions(T, groups, present)}


def _swapped_types(text: str, edit: bool, swap: TypeSwap) -> str:
    if not edit:
        return text
    i = cc.find_line(cc.lines(text), "types:")
    words = cc.type_words(cc.lines(text)[i])
    if swap.old == "creature" and swap.new == "artifact creature":
        new_words = ["artifact"] + words
    else:
        new_words = [swap.new if w == swap.old else w for w in words]
    return cc.replace_in_line(text, i, "types: " + " ".join(new_words))


def _type_swap_rows(paths: pl.EncoderPaths, C: cc.CardCorpus, mask: np.ndarray, swap: TypeSwap,
                    rng: np.random.Generator) -> list[dict]:
    if not mask.any():
        return []
    S = pl.score_arms(paths, cc.sample_rows(mask, 400, rng), [False, True],
                      lambda r, edit: _swapped_types(C.text[r], edit, swap))
    return pl.contrasts(S, pl.ContrastPlan([swap.label]))


def _type_swaps(paths: pl.EncoderPaths,
                j: pd.DataFrame, C: cc.CardCorpus, rng: np.random.Generator) -> None:
    """(ii) type-line swaps."""
    is_art, is_ench = pl.flag(j, "is_artifact"), pl.flag(j, "is_enchantment")
    one_line = C.n_abilities == 1
    specs = [
        (pl.flag(j, "is_instant") & one_line, TypeSwap("instant", "sorcery", "instant -> sorcery")),
        (pl.flag(j, "is_sorcery") & one_line, TypeSwap("sorcery", "instant", "sorcery -> instant")),
        (C.is_creature & ~is_art,
         TypeSwap("creature", "artifact creature", "creature -> artifact creature")),
        (C.is_creature & ~is_art & ~is_ench,
         TypeSwap("creature", "enchantment creature", "creature -> enchantment creature")),
    ]
    tr_rows = []
    for mask, swap in specs:
        tr_rows.extend(_type_swap_rows(paths, C, mask, swap, rng))
    pl.write_table(tr_rows, paths.out_dir / "c5_type_swaps.csv")


def _taplands(paths: pl.EncoderPaths, j: pd.DataFrame, C: cc.CardCorpus) -> None:
    """(iii) taplands: the token substitution against deleting the line."""
    stripped = C.text
    tap_i = np.array([next((i for i, ln in enumerate(cc.lines(s)) if ln == TAPPED), -1)
                      for s in stripped])
    sel = np.flatnonzero(pl.flag(j, "is_land") & (tap_i >= 0))
    print(f"[C5] taplands: {len(sel)}", flush=True)
    arms = [lambda r: stripped[r],
            lambda r: cc.replace_in_line(stripped[r], tap_i[r],
                                         "replacement: CARDNAME enters untapped."),
            lambda r: cc.drop_line(stripped[r], tap_i[r])]
    L = pl.score_arms(paths, sel, arms, lambda r, arm: arm(r))
    pl.write_table(pl.contrasts(L, pl.ContrastPlan(
        ["tapped -> untapped (token sub)", "delete the enters-tapped line"])),
        paths.out_dir / "c5_taplands.csv")


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = pl.load_frame(paths, text=True)
    C = cc.CardCorpus.of(j)
    rng = np.random.default_rng(13)
    out = _tribal_scale(paths, C, rng)
    _type_swaps(paths, j, C, rng)
    _taplands(paths, j, C)
    pl.write_summary(out, paths.out_dir / "c5_summary.json")


if __name__ == "__main__":
    sys.exit(main())
