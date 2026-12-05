"""R8 — played_rate, the encoder's loudest axis: cost, hostility, content.

Writes three files. ``s_r8.json`` holds the analysis: how much of played_rate
is cost, the AI-hostile classes' matched deficits and whether they share one
direction, and what loads on the played_rate direction.

``s_r8b.json`` asks whether that direction test is powered. A cosine of 0.05
between two 512-dim class directions only means "no shared axis" if the same
class split in half reproduces itself well above that; it also runs the
transfer test in prediction space, which does not depend on the direction
vector's noisy tail.

``s_r8c.json`` bootstraps standard errors for the matched deficits.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import probe_lib as pl
import s_common as S
from _lib.jsonio import write_json
from _lib.probe_run import run_probe
from _lib.stats import Matching, matched_deficit, wls

SD_PLAYED = pl.SD["played_rate"]
TYPE_FLAGS = ("is_creature", "is_instant", "is_sorcery", "is_artifact", "is_enchantment",
              "is_land", "is_planeswalker", "is_aura", "is_equipment", "is_vehicle",
              "is_legendary")
# A flag loads in (c) when at least this many cards carry it.
MIN_FLAG_CARDS = 40
# The (c) tables' length at each end, and the bootstrap draws of s_r8c.
N_EXTREMES = 18
N_BOOT = 200


@dataclass(frozen=True)
class HostileClasses:
    """The AI-hostile classes' members, each card's MV × broad-type matching
    cell, and each class's direction in the embedding."""

    members: dict[str, np.ndarray]
    cell: np.ndarray
    dirs: dict[str, np.ndarray]

    def deficit(self, members: np.ndarray, values: np.ndarray, weights=None) -> tuple[float, int]:
        """``members``' matched deficit of ``values`` against their cell controls."""
        return matched_deficit(Matching(self.cell, members), values, weights)


def cost_share(fr: S.ProbeFrame, rate: pl.Label) -> list[list]:
    """(a) nested WLS R² of played_rate on ever more of the card's nameable text."""
    mvc = pl.mv_controls(fr.join)
    def col(c):
        return fr.num(c, 0)

    cost = [*mvc, col("pips_total"), col("generic"), col("n_colors"),
            col("is_colorless_cost"), col("has_x"), col("hybrid")]
    types = [col(c) for c in TYPE_FLAGS]
    pt = [col("power"), col("toughness"), np.isfinite(fr.num("power")).astype(float)]
    kws = [col(c) for c in fr.join.columns if c.startswith("kw_")]
    phs = [col(c) for c in fr.join.columns if c.startswith("ph_")]
    tr, va = rate.have & fr.training, rate.have & fr.validation
    y, w = rate.y, rate.w

    rows = []
    for name, cols in (("MV, MV² only", [*mvc]),
                       ("cost line (MV, MV², pips, generic, colours, X, hybrid)", cost),
                       ("cost + type flags", cost + types),
                       ("cost + type + P/T", cost + types + pt),
                       ("cost + type + P/T + keywords", cost + types + pt + kws),
                       ("cost + type + P/T + keywords + phrases",
                        cost + types + pt + kws + phs)):
        X = np.column_stack([np.ones(len(fr))] + cols)
        b = wls(X[tr], y[tr], w[tr]).beta
        rows.append([name, len(cols), f"{pl.r_squared(y[tr], X[tr] @ b, w[tr]):.4f}",
                     f"{pl.r_squared(y[va], X[va] @ b, w[va]):.4f}"])
    probe = fr.ph.probes["played_rate"].metrics
    rows.append(["512-dim embedding, honest ridge probe", 512, f"{probe['training_r2']:.4f}",
                 f"{probe['validation_r2']:.4f}"])
    return rows


def matched_deficit_rows(fr: S.ProbeFrame, rate: pl.Label, hc: HostileClasses) -> list[list]:
    """Each class's matched deficit in the label and both probe sets' predictions."""
    targets = (rate.y, np.asarray(fr.pred_f["played_rate"], float),
               np.asarray(fr.pred_h["played_rate"], float))
    rows = []
    for name, members in hc.members.items():
        row = [name, int(members.sum())]
        for vals in targets:
            dfc, _ = hc.deficit(members, vals, rate.w)
            row += [f"{dfc:+.4f}", f"{dfc / SD_PLAYED:+.2f}"]
        rows.append(row)
    return rows


def shared_direction(fr: S.ProbeFrame, hc: HostileClasses) -> tuple[dict, np.ndarray]:
    """Whether the class directions share an axis: their cosines, the variance
    share of each singular direction, and the leading one ``u`` against the
    probes. Returns the results and ``u``."""
    names = list(hc.dirs)
    D = np.stack([hc.dirs[n] for n in names])
    out: dict = {"b_direction_cosines": [
        [names[i]] + [f"{float(D[i] @ D[j]):+.3f}" for j in range(len(names))]
        for i in range(len(names))
    ]}
    out["b_direction_names"] = names
    _, s_svd, vt_svd = np.linalg.svd(D, full_matrices=False)
    out["b_shared_component_var_share"] = [float(x) for x in (s_svd**2 / (s_svd**2).sum())]
    u = vt_svd[0]
    out["b_cos_shared_vs_played_probe"] = S.cosine(u, fr.ph.probes["played_rate"].coef)
    out["b_cos_shared_vs_score_probe"] = S.cosine(u, fr.ph.probes["play_score"].coef)
    out["b_loadings_on_shared"] = {n: float(hc.dirs[n] @ u) for n in names}
    return out, u


def deflation(fr: S.ProbeFrame, rate: pl.Label, hc: HostileClasses, u: np.ndarray) -> dict:
    """Deflate the shared direction ``u`` out of the embeddings and re-read the
    played_rate probe; also the single best-aligned direction, the probe itself."""
    emb = fr.emb
    probe = fr.ph.probes["played_rate"]
    pred_raw = emb @ probe.coef + probe.intercept
    pred_def = (emb - np.outer(emb @ u, u)) @ probe.coef + probe.intercept
    pc_pr = probe.coef / np.linalg.norm(probe.coef)
    pred_def2 = (emb - np.outer(emb @ pc_pr, pc_pr)) @ probe.coef + probe.intercept
    rows_def = []
    for name, members in hc.members.items():
        base, _ = hc.deficit(members, pred_raw, rate.w)
        defl, _ = hc.deficit(members, pred_def, rate.w)
        rows_def.append([name, f"{base:+.4f}", f"{defl:+.4f}",
                         f"{(1 - defl / base) * 100:+.0f}%" if base else "—"])
    return {"b_deflation": rows_def,
            "b_pred_sd_before_after": [float(pred_raw.std()), float(pred_def.std()),
                                       float(pred_def2.std())]}


def hostility(fr: S.ProbeFrame, rate: pl.Label, hc: HostileClasses) -> dict:
    """(b) the classes' matched deficits, whether their directions share an
    axis, and what deflating that axis does to the played_rate probe."""
    out: dict = {"b_matched_deficits": matched_deficit_rows(fr, rate, hc)}
    shared, u = shared_direction(fr, hc)
    out |= shared
    out |= deflation(fr, rate, hc, u)
    return out


def direction_loadings(fr: S.ProbeFrame, rate: pl.Label) -> dict:
    """(c) each card-table flag's MV/creature-controlled effect on the
    predicted and the label played_rate."""
    base = S.base_controls(fr.join)
    pred = np.asarray(fr.pred_f["played_rate"], float)
    rows = []
    for c in S.flag_columns(fr.join):
        fv = fr.num(c, 0)
        if fv.min() == fv.max() or ((fv > 0).sum() < MIN_FLAG_CARDS):
            continue
        X = np.column_stack([base, (fv > 0).astype(float)])
        fp = wls(X[rate.have], pred[rate.have], rate.w[rate.have])
        fl = wls(X[rate.have], rate.y[rate.have], rate.w[rate.have])
        rows.append([c, int((fv > 0).sum()), fp.beta[-1] / SD_PLAYED, fp.t[-1],
                     fl.beta[-1] / SD_PLAYED, fl.t[-1]])
    rc = pd.DataFrame(rows, columns=["feature", "n", "pred_sd", "pred_t", "label_sd", "label_t"])
    rc = rc.sort_values("pred_sd")

    def cells(frame: pd.DataFrame) -> list[list]:
        return [[r.feature, int(r.n), f"{r.pred_sd:+.3f}", f"{r.pred_t:+.1f}",
                 f"{r.label_sd:+.3f}", f"{r.label_t:+.1f}"] for r in frame.itertuples()]

    return {"c_bottom": cells(rc.head(N_EXTREMES)), "c_top": cells(rc.tail(N_EXTREMES).iloc[::-1]),
            "c_corr_pred_label_effects": float(np.corrcoef(rc.pred_sd, rc.label_sd)[0, 1]),
            "c_n_features": int(len(rc))}


def mask_of(n: int, rows) -> np.ndarray:
    """An ``n``-row mask holding ``rows``."""
    m = np.zeros(n, bool)
    m[rows] = True
    return m


def split_half_rows(emb: np.ndarray, hc: HostileClasses, rng: np.random.Generator) -> list[list]:
    """The cosine between the directions of each class's two random halves."""
    rows = []
    for name, members in hc.members.items():
        idx = np.where(members)[0]
        perm = rng.permutation(len(idx))
        v1 = S.class_direction(emb, mask_of(len(emb), idx[perm[: len(idx) // 2]]))
        v2 = S.class_direction(emb, mask_of(len(emb), idx[perm[len(idx) // 2:]]))
        rows.append([name, int(members.sum()), f"{float(v1 @ v2):+.3f}"])
    return rows


def random_set_rows(emb: np.ndarray, hc: HostileClasses, rng: np.random.Generator) -> list[list]:
    """The cosine between the directions of two random sets as large as each class."""
    n = len(emb)
    rows = []
    for name, members in hc.members.items():
        k = int(members.sum())
        va = S.class_direction(emb, mask_of(n, rng.choice(n, k, replace=False)))
        vb = S.class_direction(emb, mask_of(n, rng.choice(n, k, replace=False)))
        rows.append([name, k, f"{float(va @ vb):+.3f}"])
    return rows


def transfer_rows(emb: np.ndarray, hc: HostileClasses) -> list[list]:
    """Class b's cards scored with class a's direction: the matched mean
    projection difference, class b against its MV×type controls."""
    rows = []
    for a in hc.members:
        proj = emb @ hc.dirs[a]
        row = [a]
        for members in hc.members.values():
            diff, n_cells = hc.deficit(members, proj)
            row.append(f"{diff / proj.std():+.2f}" if n_cells else "—")
        rows.append(row)
    return rows


def direction_reliability(fr: S.ProbeFrame, hc: HostileClasses) -> dict:
    """Split-half reliability of each class direction against two random
    same-sized sets, and the transfer matrix in prediction space."""
    rng = np.random.default_rng(42)
    rows_rel = split_half_rows(fr.emb, hc, rng)
    null = random_set_rows(fr.emb, hc, rng)
    return {"split_half_cosine": rows_rel, "random_set_cosine": null,
            "transfer_matrix_sd_units": transfer_rows(fr.emb, hc),
            "transfer_names": list(hc.members)}


def deficit_errors(fr: S.ProbeFrame, rate: pl.Label, hc: HostileClasses) -> list[list]:
    """The matched played_rate deficits with a 200-draw card bootstrap SE."""
    def deficit(members, vals, idx):
        return matched_deficit(Matching(hc.cell[idx], members[idx]), vals[idx], rate.w[idx])[0]

    rng = np.random.default_rng(42)
    n = len(fr)
    rows = []
    for name, members in hc.members.items():
        row = [name, int(members.sum())]
        for vals in (rate.y, np.asarray(fr.pred_f["played_rate"], float)):
            point = deficit(members, vals, np.arange(n))
            boots = np.array([deficit(members, vals, rng.integers(0, n, n))
                              for _ in range(N_BOOT)])
            se = float(np.nanstd(boots))
            row += [f"{point:+.4f}", f"{se:.4f}", f"{point / SD_PLAYED:+.2f}",
                    f"{se / SD_PLAYED:.2f}"]
        rows.append(row)
        print(row, flush=True)
    return rows


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    rate = fr.label("played_rate")
    classes = S.hostile_classes(fr.join)
    hc = HostileClasses(classes, S.control_cells(fr.join),
                        {name: S.class_direction(fr.emb, members)
                         for name, members in classes.items()})

    out: dict = {"a_nested_r2": cost_share(fr, rate)}
    out |= hostility(fr, rate, hc)
    out |= direction_loadings(fr, rate)
    write_json(args.out_dir / "s_r8.json", out, indent=1)
    print(json.dumps(out, indent=1, default=float))

    robust = direction_reliability(fr, hc)
    write_json(args.out_dir / "s_r8b.json", robust, indent=1)
    print(json.dumps(robust, indent=1, default=float))

    write_json(args.out_dir / "s_r8c.json",
               {"matched_deficits_with_se": deficit_errors(fr, rate, hc)}, indent=1)


if __name__ == "__main__":
    sys.exit(main())
