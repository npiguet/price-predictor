"""C9 — the full two-keyword interaction matrix, encoder-side.

Generalises the c1b deathtouch x trample 2x2 to all 120 pairs of the
sixteen studied keywords. Every arm adds exactly two ``static:`` lines to
the same base creature, so the line-add layout artifact cancels; the slot
a pair does not use is filled with the control keyword ``fear``, which is
outside the studied set, and any additive value it has cancels in the
interaction term::

    interaction(A, B) = P(A, B) - P(A, fear) - P(fear, B) + P(fear, fear)

Positive interaction means the pair is worth more together than the two
keywords separately (deathtouch+trample); negative means the second
keyword is partly wasted (two forms of evasion). Both slot orders are
encoded and averaged. Base creatures are keywordless, at most one ability
line, power+toughness 3-10, as in c1b.

Writes ``c9_kw_pairs.csv`` (one row per unordered pair, bootstrap CI over
base creatures) and prints the strongest interactions in both directions.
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

KEYWORDS = cc.KEYWORDS
CONTROL = "fear"
N_BASE = 150
SEED = 7


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def base_creatures(C: cc.CardCorpus) -> np.ndarray:
    """Keywordless creatures with at most one ability line and P+T 3-10, as in c1b."""
    total = C.power + C.toughness
    return (C.is_creature & C.has_statline & (C.kw_count == 0) & (C.n_abilities <= 1)
            & (total >= 3) & (total <= 10))


def keyword_pairs() -> list[tuple[str, str]]:
    """Every unordered pair of the studied keywords, in keyword order."""
    return [(a, b) for i, a in enumerate(KEYWORDS) for b in KEYWORDS[i + 1:]]


def keyword_arms(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The arms per base: control-control, the (K, ctrl) and (ctrl, K) singles,
    and both orders of every pair."""
    arms: list[tuple[str, str]] = [(CONTROL, CONTROL)]
    arms += [(k, CONTROL) for k in KEYWORDS]
    arms += [(CONTROL, k) for k in KEYWORDS]
    arms += [(a, b) for a, b in pairs]
    arms += [(b, a) for a, b in pairs]
    return arms


@dataclass(frozen=True)
class PairReads:
    """Every base creature's read under every keyword arm, by arm."""

    scored: pl.Scored
    column: dict[tuple[str, str], int]

    def arm(self, a: str, b: str) -> np.ndarray:
        return self.scored.sp[:, self.column[(a, b)]]

    def interaction(self, a: str, b: str) -> np.ndarray:
        """P(a, b) - P(a, fear) - P(fear, b) + P(fear, fear), per base."""
        return (self.arm(a, b) - self.arm(a, CONTROL) - self.arm(CONTROL, b)
                + self.arm(CONTROL, CONTROL))

    def pair_row(self, a: str, b: str) -> dict:
        """The pair's interaction over both slot orders, with its CI."""
        inter_ab, inter_ba = self.interaction(a, b), self.interaction(b, a)
        inter = (inter_ab + inter_ba) / 2
        joint = (self.arm(a, b) + self.arm(b, a)) / 2 - self.arm(CONTROL, CONTROL)
        off = float(self.scored.off[:, [self.column[(a, b)], self.column[(b, a)]]].mean())
        return {
            "kw_a": a, "kw_b": b, "n": len(inter),
            **pl.mean_ci(inter, "interaction_sd", n_boot=1000),
            "joint_vs_control_sd": float(joint.mean()),
            "order_gap_sd": float((inter_ab - inter_ba).mean()),
            "frac_pos": float((inter > 0).mean()),
            "off_manifold": off,
        }


def centered_interactions(rows: list[dict]) -> list[float]:
    """Each pair's interaction double-centred over the symmetric pair matrix.

    The fear-referenced values are only identified relative to fear's own
    interactions; double-centring (subtract each keyword's mean interaction,
    add back the grand mean) removes any additive per-keyword reference and
    leaves the pair-specific structure.
    """
    M = pd.DataFrame(np.nan, index=KEYWORDS, columns=KEYWORDS)
    for r in rows:
        M.loc[r["kw_a"], r["kw_b"]] = r["interaction_sd"]
        M.loc[r["kw_b"], r["kw_a"]] = r["interaction_sd"]
    row_mean = M.mean(axis=1)
    grand = float(np.nanmean(M.to_numpy()))
    return [r["interaction_sd"] - row_mean[r["kw_a"]] - row_mean[r["kw_b"]] + grand
            for r in rows]


def report(out: pd.DataFrame) -> None:
    """Print the significant count, both tails and the c1b sanity pair."""
    sig = out[(out["ci_lo"] > 0) | (out["ci_hi"] < 0)]
    print(f"\npairs with CI excluding zero: {len(sig)} of {len(out)}")
    print("\nstrongest positive interactions:")
    print(out.head(10).round(3).to_string(index=False))
    print("\nstrongest negative interactions:")
    print(out.tail(10).round(3).to_string(index=False))
    dt = out[(out["kw_a"] == "deathtouch") & (out["kw_b"] == "trample")]
    print("\nsanity: deathtouch x trample, the pair c1b's 2x2 reads with vigilance/reach "
          "controls:")
    print(dt.round(3).to_string(index=False))


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    C = cc.CardCorpus.of(pl.load_frame(paths, text=True))
    base = cc.sample_rows(base_creatures(C), N_BASE, np.random.default_rng(SEED))

    pairs = keyword_pairs()
    arms = keyword_arms(pairs)
    print(f"encoding {len(base) * len(arms)} texts ({len(base)} bases x {len(arms)} arms)",
          flush=True)
    scored = pl.score_arms(paths, base, arms, lambda r, kk: cc.add_line(
        cc.add_line(C.text[r], f"static: {kk[0]}"), f"static: {kk[1]}"))
    reads = PairReads(scored, {arm: i for i, arm in enumerate(arms)})

    rows = [reads.pair_row(a, b) for a, b in pairs]
    out = pd.DataFrame(rows)
    out["interaction_centered_sd"] = centered_interactions(rows)
    out = out.sort_values("interaction_sd", ascending=False)
    out.to_csv(paths.out_dir / "c9_kw_pairs.csv", index=False)
    report(out)


if __name__ == "__main__":
    sys.exit(main())
