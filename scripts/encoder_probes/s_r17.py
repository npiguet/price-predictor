"""R17 — the divergence table: where the encoder disagrees with its labels."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import probe_lib as pl
import s_common as S
from _lib.jsonio import write_json
from _lib.probe_run import run_probe
from _lib.stats import wcorr, weighted_rms, wls

HEADS = ("score_play", "played_rate")
NAMED = ["ph_cycling", "ph_morph", "ph_sweeper", "ph_counterspell", "ai_remove_deck",
         "ph_kicker", "kw_defender", "ph_uncond_removal"]
RARITIES = ("common", "uncommon", "rare", "mythic")
ERAS = ((1993, 1999), (2000, 2006), (2007, 2013), (2014, 2019), (2020, 2027))

# A card-table flag is tested when at least this many cards are on each side of it.
MIN_FLAG_SIDE = 40
# A feature is tested on a head when this many of its cards carry the head's label,
# and in a fit when that fit's rows hold this many rows and this many feature cards.
MIN_FEATURE_CARDS = 20
MIN_FIT_ROWS = 50
MIN_FIT_FEATURE_CARDS = 10
# A decile's mean residual needs this many rows.
MIN_DECILE_ROWS = 10
# A divergence is a hit when its raw effect is this large and this clear.
HIT_SD = 0.10
HIT_T = 3
# A rare mechanic: a flag on at least RARE_MIN and fewer than RARE_MAX cards;
# a rare class's own row needs RARE_MIN labelled cards.
RARE_MIN = 20
RARE_MAX = 200
# The neighbourhood's size, and the thin-observation stratum's n_in_deck ceiling.
K_NEIGHBOURS = 10
THIN_N_IN_DECK = 200


@dataclass(frozen=True)
class HeadResidual:
    """One head's label, its weight, the rows carrying both, and both probe
    sets' prediction − label (``fidelity``, ``honest``)."""

    head: str
    y: np.ndarray
    w: np.ndarray
    have: np.ndarray
    fidelity: np.ndarray
    honest: np.ndarray

    @property
    def sd(self) -> float:
        return pl.SD[self.head]


@dataclass(frozen=True)
class Scope:
    """One fit's residual and the rows it is read on: ``tag`` names both."""

    tag: str
    residual: np.ndarray
    rows: np.ndarray


def residuals(fr: S.ProbeFrame) -> dict[str, HeadResidual]:
    """Per head: the label, its weight, and both probe sets' prediction − label."""
    resid = {}
    for head in HEADS:
        lab = fr.label(head)
        resid[head] = HeadResidual(head, lab.y, lab.w, lab.have,
                                   np.asarray(fr.pred_f[head], float) - lab.y,
                                   np.asarray(fr.pred_h[head], float) - lab.y)
    return resid


def scopes(fr: S.ProbeFrame, r: HeadResidual) -> tuple[Scope, Scope]:
    """The fidelity fit over every card, the honest fit over the val cards."""
    return (Scope("fidelity/all", r.fidelity, np.ones(len(fr), bool)),
            Scope("honest/val", r.honest, fr.val))


def residual_sds(fr: S.ProbeFrame, resid: dict[str, HeadResidual]) -> dict:
    out = {}
    for head, r in resid.items():
        hv = r.have
        out[f"resid_sd_{head}"] = {
            "fidelity, all": weighted_rms(r.fidelity[hv], r.w[hv]),
            "honest, val": weighted_rms(r.honest[hv & fr.val], r.w[hv & fr.val]),
            "label SD": r.sd,
        }
    return out


def features(fr: S.ProbeFrame, n_in: np.ndarray, dec: np.ndarray) -> dict[str, np.ndarray]:
    """The card-table flags common enough to test, plus the blacklist, two
    hostile classes, rarity, print era and n_in_deck decile."""
    join = fr.join
    hostile = S.hostile_classes(join)
    extra = {
        "ai_remove_deck": fr.num("ai_remove_deck", 0) > 0,
        "mana rock (noncreature nonland artifact, taps for mana)": hostile["mana rock"],
        "fog / prevent damage": hostile["fog / prevent damage"],
    }
    for r_ in RARITIES:
        extra[f"rarity={r_}"] = (join["first_rarity"] == r_).to_numpy()
    yr = fr.num("first_year")
    for lo, hi in ERAS:
        extra[f"first printed {lo}-{hi}"] = (yr >= lo) & (yr <= hi)
    for k in range(int(np.nanmax(dec)) + 1):
        lo, hi = n_in[dec == k].min(), n_in[dec == k].max()
        extra[f"n_in_deck decile {k + 1} ({int(lo)}–{int(hi)})"] = np.asarray(dec == k)

    flags = {c: fr.num(c, 0) > 0 for c in S.flag_columns(join)}
    feats = {c: v for c, v in flags.items()
             if MIN_FLAG_SIDE <= v.sum() <= len(join) - MIN_FLAG_SIDE}
    feats.update(extra)
    return feats


def divergence_row(r: HeadResidual, scope: Scope, feature: tuple[str, np.ndarray],
                   base: np.ndarray) -> dict | None:
    """One feature's raw and MV/creature-adjusted effect on one fit's residual,
    or None when the fit's rows are too few."""
    name, fv = feature
    mm = r.have & np.isfinite(fv) & scope.rows
    if mm.sum() < MIN_FIT_ROWS or fv[mm].sum() < MIN_FIT_FEATURE_CARDS:
        return None
    ff = fv[mm].astype(float)
    res, w = scope.residual[mm], r.w[mm]
    raw = wls(np.column_stack([np.ones(int(mm.sum())), ff]), res, w)
    adj = wls(np.column_stack([base[mm], ff]), res, w)
    return {
        "head": r.head, "fit": scope.tag, "feature": name, "n": int(fv[mm].sum()),
        "raw_sd": raw.beta[-1] / r.sd, "raw_t": raw.t[-1],
        "adj_sd": adj.beta[-1] / r.sd, "adj_t": adj.t[-1],
    }


def tested_features(r: HeadResidual, feats: dict) -> list[tuple[str, np.ndarray]]:
    """The features enough of whose cards carry the head's label."""
    return [(name, fv) for name, fv in feats.items()
            if fv[r.have & np.isfinite(fv)].sum() >= MIN_FEATURE_CARDS]


def divergence_table(fr: S.ProbeFrame, resid: dict[str, HeadResidual], feats: dict,
                     base: np.ndarray) -> pd.DataFrame:
    """Each feature's raw and MV/creature-adjusted effect on each residual."""
    rows = [divergence_row(r, scope, feature, base)
            for r in resid.values()
            for feature, scope in product(tested_features(r, feats), scopes(fr, r))]
    return pd.DataFrame([row for row in rows if row is not None])


def hits(div: pd.DataFrame) -> dict:
    """The large, clear divergences, and the cells the prior named."""
    big = (div.raw_sd.abs() >= HIT_SD) & (div.raw_t.abs() > HIT_T)
    hf = div[(div.fit == "fidelity/all") & big].sort_values(["head", "raw_sd"])
    hh = div[(div.fit == "honest/val") & big].sort_values(["head", "raw_sd"])
    return {
        "r17_hits": [[h.head, h.feature, h.n, f"{h.raw_sd:+.3f}", f"{h.raw_t:+.1f}",
                      f"{h.adj_sd:+.3f}", f"{h.adj_t:+.1f}"] for h in hf.itertuples()],
        "r17_n_tested": int((div.fit == "fidelity/all").sum()),
        "r17_n_hits": int(len(hf)),
        "r17_hits_honest": [[h.head, h.feature, h.n, f"{h.raw_sd:+.3f}", f"{h.raw_t:+.1f}"]
                            for h in hh.itertuples()],
        "r17_named_cells": [
            [r.head, r.fit, r.feature, r.n, f"{r.raw_sd:+.3f}", f"{r.raw_t:+.1f}",
             f"{r.adj_sd:+.3f}", f"{r.adj_t:+.1f}"]
            for r in div[div.feature.isin(NAMED)].itertuples()],
    }


def decile_cells(fr: S.ProbeFrame, r: HeadResidual, decile: np.ndarray) -> list[str]:
    """The head's mean residual in the decile under each fit, "—" when too few rows."""
    cells = []
    for scope in scopes(fr, r):
        sub = decile & r.have & scope.rows
        cells.append("—" if sub.sum() < MIN_DECILE_ROWS else
                     f"{np.average(scope.residual[sub], weights=r.w[sub]) / r.sd:+.3f}")
    return cells


def decile_profile(fr: S.ProbeFrame, resid: dict[str, HeadResidual], n_in: np.ndarray,
                   dec: np.ndarray) -> list[list]:
    """Mean residual per n_in_deck decile, both heads and both fits."""
    rows = []
    for k in range(int(np.nanmax(dec)) + 1):
        m = np.asarray(dec == k)
        row = [k + 1, f"{int(n_in[m].min())}–{int(n_in[m].max())}", int(m.sum())]
        for r in resid.values():
            row += decile_cells(fr, r, m)
        rows.append(row)
    return rows


def blacklist(fr: S.ProbeFrame, resid: dict[str, HeadResidual], base: np.ndarray) -> list[list]:
    """The Forge AI blacklist's residual, raw and MV/creature-adjusted."""
    bl = fr.num("ai_remove_deck", 0) > 0
    rows = []
    for r in resid.values():
        for scope in scopes(fr, r):
            res = scope.residual
            m = r.have & scope.rows
            fit = wls(np.column_stack([base[m], bl[m].astype(float)]), res[m], r.w[m])
            mb = np.average(res[m & bl], weights=r.w[m & bl]) / r.sd
            mn = np.average(res[m & ~bl], weights=r.w[m & ~bl]) / r.sd
            rows.append([r.head, scope.tag, int((m & bl).sum()), f"{mb:+.3f}", f"{mn:+.3f}",
                         f"{fit.beta[-1] / r.sd:+.3f}",
                         f"{fit.se[-1] / r.sd:.3f}", f"{fit.t[-1]:+.1f}"])
    return rows


def rare_flags(fr: S.ProbeFrame) -> dict[str, np.ndarray]:
    """The card-table flags of a rare mechanic."""
    flags = {c: fr.num(c, 0) > 0 for c in S.flag_columns(fr.join)}
    return {c: v for c, v in flags.items() if RARE_MIN <= v.sum() < RARE_MAX}


def pull_row(r: HeadResidual, scope: Scope, subset: tuple[str, np.ndarray],
             pull: np.ndarray) -> list | None:
    """The fit's residual regressed on the neighbourhood pull over one subset of
    cards, or None when the subset is too thin."""
    sub_name, sub = subset
    m = r.have & np.isfinite(pull) & sub & scope.rows
    if m.sum() < MIN_FIT_ROWS:
        return None
    res = scope.residual
    fit = wls(np.column_stack([np.ones(int(m.sum())), pull[m]]), res[m], r.w[m])
    return [r.head, scope.tag, sub_name, int(m.sum()), f"{fit.beta[1]:+.4f}",
            f"{fit.se[1]:.4f}", f"{fit.t[1]:+.1f}", f"{wcorr(res[m], pull[m], r.w[m]):+.3f}"]


def pull_rows(fr: S.ProbeFrame, r: HeadResidual, nb_idx: np.ndarray,
              subsets: tuple[tuple[str, np.ndarray], ...]) -> list[list]:
    """:func:`pull_row` for both fits of the head and every subset of cards."""
    pull = S.neighbour_mean(r.y, nb_idx) - r.y
    rows = [pull_row(r, scope, subset, pull)
            for scope, subset in product(scopes(fr, r), subsets)]
    return [row for row in rows if row is not None]


def rare_class_rows(r: HeadResidual, rare: dict[str, np.ndarray],
                    nb_idx: np.ndarray) -> list[list]:
    """Per rare class, most cards first: the fidelity residual and the pull."""
    rows = []
    for c, v in sorted(rare.items(), key=lambda kv: -kv[1].sum()):
        m = r.have & v
        if m.sum() < RARE_MIN:
            continue
        nb_mean = S.neighbour_mean(r.y, nb_idx[m])
        rows.append([c, int(m.sum()),
                     f"{np.average(r.fidelity[m], weights=r.w[m]) / r.sd:+.3f}",
                     f"{np.nanmean(nb_mean - r.y[m]) / r.sd:+.3f}"])
    return rows


def neighbourhood(fr: S.ProbeFrame, resid: dict[str, HeadResidual], n_in: np.ndarray,
                  out_dir: Path) -> dict:
    """Is the residual pulled toward the embedding neighbourhood's labels?
    Saves the k=10 neighbour table ``s_r17b.py`` reuses into ``out_dir``."""
    nb_idx = S.top_k_cosine(fr.emb / np.linalg.norm(fr.emb, axis=1, keepdims=True),
                            K_NEIGHBOURS)
    np.save(out_dir / "s_r17_neighbours.npy", nb_idx)

    rare = rare_flags(fr)
    any_rare = (np.any(np.stack(list(rare.values())), 0) if rare
                else np.zeros(len(fr), bool))
    subsets = (("all cards", np.ones(len(fr), bool)), ("rare-mechanic cards", any_rare),
               (f"n_in_deck < {THIN_N_IN_DECK}", n_in < THIN_N_IN_DECK))
    rows = [row for r in resid.values() for row in pull_rows(fr, r, nb_idx, subsets)]
    # per rare class (fidelity): is each pulled toward its neighbourhood?
    return {"r17_rare_classes": {c: int(v.sum()) for c, v in rare.items()},
            "r17_neighbourhood": rows,
            "r17_rare_class_rows": rare_class_rows(resid["score_play"], rare, nb_idx)}


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    n_in = fr.num("n_in_deck")
    dec = pd.qcut(n_in, 10, labels=False, duplicates="drop")
    base = S.base_controls(fr.join)
    resid = residuals(fr)

    out = residual_sds(fr, resid)
    div = divergence_table(fr, resid, features(fr, n_in, dec), base)
    div.to_pickle(args.out_dir / "s_r17_divergence.pkl")
    out |= hits(div)
    out["r17_decile_profile"] = decile_profile(fr, resid, n_in, dec)
    out["r17_blacklist"] = blacklist(fr, resid, base)
    out |= neighbourhood(fr, resid, n_in, args.out_dir)

    write_json(args.out_dir / "s_r17.json", out, indent=1)
    print(json.dumps(out, indent=1, default=float)[:12000])


if __name__ == "__main__":
    sys.exit(main())
