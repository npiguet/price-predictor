"""R1b — line-attribution index: does `flying` pay only where it belongs?

Three counterfactual families, all read off the fidelity/weighted
``score_play`` probe and all gated through the manifold check:

A. **Single-line fliers** — creatures whose only ability line is
   ``static: flying``. Variants: original / flying deleted / deleted +
   a *spell* line that grants flying to something else / deleted + a
   *static* line that mentions flying under negation. The attribution
   index Δ(iii−ii)/Δ(i−ii) is 0 if the encoder pays the keyword only in
   its own slot and 1 if it pays the bare token wherever it appears.

B. **Real multi-line fliers** — delete ``static: flying`` from 300 random
   ones; the realistic-card estimate of the same premium.

C. **Matched non-fliers** — add ``static: flying`` to 300 non-flying
   creatures matched to (B) on mana value and power/toughness; the
   bidirectional check |Δadd| vs |Δremove|.

Outputs ``r1b_*.csv`` + ``r1b_summary.json`` in ``--out-dir``.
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
from _domain.card import Card  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci, match_without_replacement  # noqa: E402

GRANT_LINE = "spell[1]: target creature gains flying until end of turn."
NEGATED_LINE = "static: CARDNAME can't block creatures with flying."
FLY_LINE = "static: flying"
GATE = pl.MANIFOLD_GATE
N_SAMPLE = 300
SEED = 4242
SD_SCORE_PLAY = pl.SD["score_play"]
# Family A's own variants: the wide table also carries family C's
# ``ii_added`` column, NaN on every family-A row, which no gate may read.
FAMILY_A_VARIANTS = ("i_original", "ii_deleted", "iii_grant_spell", "iv_negated_static")
# The fewest family-A cards a summary is computed over.
MIN_FAMILY_A = 5


def drop_line(lines: list[str], target: str) -> list[str]:
    return [ln for ln in lines if ln.strip() != target]


def ratio_boot_ci(num: np.ndarray, den: np.ndarray, n: int = 4000, seed: int = 0):
    """Bootstrap CI of mean(num)/mean(den) over paired cards."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    draws = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


@dataclass(frozen=True)
class FlierPools:
    """The frame rows of the creatures each family draws from: ``singles``
    whose one ability line is ``static: flying``, ``multi`` with it among
    others, ``nonfly`` that never mention flying."""

    singles: list[int]
    multi: list[int]
    nonfly: list[int]

    @classmethod
    def classify(cls, lines_by_idx: dict[int, list[str]], texts: pd.Series) -> FlierPools:
        pools = cls([], [], [])
        for i, lines in lines_by_idx.items():
            if Card.of(texts[i]).is_creature:
                pools._add(i, lines)
        return pools

    def _add(self, i: int, lines: list[str]) -> None:
        ab = [ln for ln in lines if ln.startswith(cc.ABILITY_PREFIXES)]
        has_fly = any(ln.strip() == FLY_LINE for ln in ab)
        if has_fly:
            (self.singles if len(ab) == 1 else self.multi).append(i)
        elif "flying" not in "\n".join(lines).lower():
            self.nonfly.append(i)


def match_nonfliers(join: pd.DataFrame, fliers: list[int], nonfly: list[int]) -> list[tuple]:
    """``(flier, non-flier, distance)`` greedily matched on (mv, power,
    toughness); a statline that is not plain digits (*/*, X/X) has no
    position to match on."""
    literal = np.array([cc.has_literal_pt(t) for t in join["text"]])
    stats = np.column_stack([pl.num(join, "mv"),
                             np.where(literal, pl.num(join, "power"), np.nan),
                             np.where(literal, pl.num(join, "toughness"), np.nan)])
    feats = stats[nonfly]
    ok = np.isfinite(feats).all(axis=1)
    pool_idx = np.array(nonfly)[ok]
    queries = [i for i in fliers if np.isfinite(stats[i]).all()]
    return [(queries[q], int(pool_idx[j]), d)
            for q, j, d in match_without_replacement(stats[queries], feats[ok])]


def single_variants(i: int, base: list[str]) -> list[pl.Variant]:
    stripped = drop_line(base, FLY_LINE)
    return [
        pl.Variant("single", i, "i_original", "\n".join(base)),
        pl.Variant("single", i, "ii_deleted", "\n".join(stripped)),
        pl.Variant("single", i, "iii_grant_spell", "\n".join(stripped + [GRANT_LINE])),
        pl.Variant("single", i, "iv_negated_static", "\n".join(stripped + [NEGATED_LINE])),
    ]


def family_variants(lines_by_idx: dict[int, list[str]], singles: list[int],
                    multi_s: list[int], matched: list[tuple]) -> list[pl.Variant]:
    """Every variant text of the three families, in the order they are encoded."""
    specs: list[pl.Variant] = []
    for i in singles:
        specs += single_variants(i, lines_by_idx[i])
    for i in multi_s:
        base = lines_by_idx[i]
        specs += [
            pl.Variant("multi", i, "i_original", "\n".join(base)),
            pl.Variant("multi", i, "ii_deleted", "\n".join(drop_line(base, FLY_LINE))),
        ]
    for _, j, _ in matched:
        base = lines_by_idx[j]
        specs += [
            pl.Variant("nonfly", j, "i_original", "\n".join(base)),
            pl.Variant("nonfly", j, "ii_added", "\n".join(base + [FLY_LINE])),
        ]
    return specs


def wide_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per card, with a ``score_play__<variant>`` and a
    ``manifold_dist__<variant>`` column per variant."""
    wide = frame.pivot_table(index=["family", "row", "name"], columns="variant",
                             values=["score_play", "manifold_dist"])
    wide.columns = [f"{a}__{b}" for a, b in wide.columns]
    return wide.reset_index()


def delta(sub: pd.DataFrame, variant: str, reference: str) -> np.ndarray:
    """Per card, ``score_play`` under ``variant`` minus under ``reference``."""
    return (sub[f"score_play__{variant}"] - sub[f"score_play__{reference}"]).to_numpy()


def premium_record(d: np.ndarray) -> dict:
    lo, hi = bootstrap_ci(d, Resample(seed=1))
    return {"mean": float(d.mean()), "mean_sd_units": float(d.mean() / SD_SCORE_PLAY),
            "ci95": [lo, hi], "ci95_sd_units": [lo / SD_SCORE_PLAY, hi / SD_SCORE_PLAY],
            "frac_positive": float((d > 0).mean())}


def attribution_record(sub: pd.DataFrame) -> dict:
    """Family A over ``sub``: the true premium, the two misplaced-token
    premiums, and their attribution indices."""
    d_true = delta(sub, "i_original", "ii_deleted")
    d_grant = delta(sub, "iii_grant_spell", "ii_deleted")
    d_neg = delta(sub, "iv_negated_static", "ii_deleted")
    rec: dict = {"n": int(len(sub))}
    for key, d in (("true_flying_premium", d_true), ("grant_spell", d_grant),
                   ("negated_static", d_neg)):
        rec[key] = premium_record(d)
    for key, d in (("attribution_index_grant", d_grant), ("attribution_index_negated", d_neg)):
        lo, hi = ratio_boot_ci(d, d_true, seed=2)
        rec[key] = {"point": float(d.mean() / d_true.mean()), "ci95": [lo, hi]}
    return rec


def on_manifold(A: pd.DataFrame) -> pd.DataFrame:
    """The family-A cards whose every variant is within the manifold gate."""
    cols = [f"manifold_dist__{v}" for v in FAMILY_A_VARIANTS]
    return A[(A[cols] <= GATE).all(axis=1)]


def family_a_summaries(wide: pd.DataFrame) -> dict:
    """``family_A_all`` and ``family_A_on_manifold``, each left out below
    ``MIN_FAMILY_A`` cards."""
    A = wide[wide["family"] == "single"].copy()
    out = {}
    for excl, tag in ((False, "all"), (True, "on_manifold")):
        sub = on_manifold(A) if excl else A
        if len(sub) < MIN_FAMILY_A:
            continue
        rec = attribution_record(sub)
        rec["n_off_manifold_any"] = int(len(A) - len(sub)) if excl else None
        out[f"family_A_{tag}"] = rec
    return out


def shift_record(d: np.ndarray, seed: int, n_off_manifold: int) -> dict:
    lo, hi = bootstrap_ci(d, Resample(seed=seed))
    return {
        "n": int(len(d)), "mean": float(d.mean()),
        "mean_sd_units": float(d.mean() / SD_SCORE_PLAY), "ci95": [lo, hi],
        "frac_positive": float((d > 0).mean()),
        "n_off_manifold": n_off_manifold,
    }


def bidirectional_summaries(wide: pd.DataFrame) -> dict:
    """Family B (flying removed from real fliers), family C (added to matched
    non-fliers) and the ratio of the two premiums."""
    B = wide[wide["family"] == "multi"].copy()
    d_rem = delta(B, "i_original", "ii_deleted")
    C = wide[wide["family"] == "nonfly"].copy()
    d_add = delta(C, "ii_added", "i_original")
    return {
        "family_B_remove_from_real_fliers": shift_record(
            d_rem, 3, int((B["manifold_dist__ii_deleted"] > GATE).sum())),
        "family_C_add_to_nonfliers": shift_record(
            d_add, 4, int((C["manifold_dist__ii_added"] > GATE).sum())),
        "bidirectional_ratio_add_over_remove": float(d_add.mean() / d_rem.mean()),
    }


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths, text=True)

    lines_by_idx = {i: cc.lines(t) for i, t in enumerate(join["text"])}
    pools = FlierPools.classify(lines_by_idx, join["text"])
    rng = np.random.default_rng(SEED)
    multi_s = sorted(rng.choice(pools.multi, min(N_SAMPLE, len(pools.multi)), replace=False))
    matched = match_nonfliers(join, multi_s, pools.nonfly)

    print(f"single-line fliers {len(pools.singles)} | multi-line fliers {len(pools.multi)} "
          f"(sampled {len(multi_s)}) | matched non-fliers {len(matched)}", flush=True)

    frame = pl.score_variants(paths, family_variants(lines_by_idx, pools.singles, multi_s,
                                                     matched), join)
    frame.to_csv(paths.out_dir / "r1b_variants.csv", index=False)
    wide = wide_table(frame)
    wide.to_csv(paths.out_dir / "r1b_wide.csv", index=False)

    out: dict = {"n_single": len(pools.singles), "n_multi_pool": len(pools.multi),
                 "n_multi_sampled": len(multi_s), "n_matched": len(matched),
                 "label_sd_score_play": SD_SCORE_PLAY,
                 **family_a_summaries(wide), **bidirectional_summaries(wide)}
    pl.write_summary(out, paths.out_dir / "r1b_summary.json")


if __name__ == "__main__":
    sys.exit(main())
