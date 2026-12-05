"""T7 B, land-count opinion (H-landcount): which nonland card count (22, the built 23,
or 24) the scorer prefers for real gen-4 decks, overall and by deck curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import pearson
from scorer_probes.t7_artifacts_parts.common import SEED, AlignedPair, Scoring, quantile_bins

VARIANTS = ("v22", "v23", "v24", "v22_rand", "v24_rand")
LABELS = ["22 nonland cards", "23 nonland cards (as built)", "24 nonland cards"]
MV_BINS = (5, 8)        # at most 5 curve bins, about 8 decks each
# Shares of decks wanting the 24th nonland card above (below) which the opinion is unconditional.
ALWAYS, NEVER = 0.95, 0.05


def variants(pairs: list[AlignedPair]) -> list[list[str]]:
    """Each deck's five variants in ``VARIANTS`` order: the worst-label nonland card
    dropped, as built, the best-label unused nonland card added, then a random nonland card
    dropped and a random one added (the controls)."""
    rng = np.random.default_rng([SEED, 1])
    lists: list[list[str]] = []
    for rec in pairs:
        nonlands, lands, unused = rec.nonlands, rec.lands, rec.unused
        worst = int(np.argmin(np.array(rec.nonland_labels, dtype=float)))
        best = int(np.argmax(np.array(rec.unused_labels, dtype=float)))
        r_drop = int(rng.integers(len(nonlands)))
        r_add = int(rng.integers(len(unused)))
        lists += [lands + [c for k, c in enumerate(nonlands) if k != worst],
                  lands + nonlands,
                  lands + nonlands + [unused[best]],
                  lands + [c for k, c in enumerate(nonlands) if k != r_drop],
                  lands + nonlands + [unused[r_add]]]
    return lists


@dataclass(frozen=True)
class VariantScores:
    """Per variant, every deck's score; the deltas against the built deck."""

    scores: dict[str, np.ndarray]

    @classmethod
    def of(cls, s: np.ndarray) -> VariantScores:
        n = len(VARIANTS)
        return cls({v: s[j::n].copy() for j, v in enumerate(VARIANTS)})

    def delta(self, variant: str) -> np.ndarray:
        return self.scores[variant] - self.scores["v23"]

    def deltas(self) -> dict[str, np.ndarray]:
        """d22, d24, d22_rand and d24_rand: each variant against the built deck."""
        return {f"d{v[1:]}": self.delta(v) for v in VARIANTS if v != "v23"}

    def means(self) -> dict[str, float]:
        return {v: float(s.mean()) for v, s in self.scores.items()}

    @property
    def pref(self) -> np.ndarray:
        """0 -> 22 nonland cards, 1 -> 23, 2 -> 24."""
        S = self.scores
        return np.argmax(np.column_stack([S["v22"], S["v23"], S["v24"]]), axis=1)


def _print_preference(pref: np.ndarray) -> None:
    print("\n### Which nonland card count does the scorer prefer?\n")
    print_table(["variant", "share preferred", "n"],
                [[lb, f"{100 * (pref == k).mean():.1f}%", int((pref == k).sum())]
                 for k, lb in enumerate(LABELS)])


def _delta_summary(d: np.ndarray) -> dict:
    return {"mean": float(d.mean()), "median": float(np.median(d)),
            "std": float(d.std()), "share_gt0": float((d > 0).mean())}


def _print_deltas(deltas: dict[str, np.ndarray]) -> None:
    print("\n### Score deltas vs the as-built 23-nonland-card deck\n")
    rows = [("drop worst-label nonland card -> 22", deltas["d22"]),
            ("add best-label nonland card   -> 24", deltas["d24"]),
            ("drop RANDOM nonland card      -> 22 (control)", deltas["d22_rand"]),
            ("add RANDOM nonland card       -> 24 (control)", deltas["d24_rand"])]
    print_table(["change", "mean dScore", "median", "std", "share > 0"],
                [[name, f"{d.mean():+.4f}", f"{np.median(d):+.4f}", f"{d.std():.4f}",
                  f"{100 * (d > 0).mean():.1f}%"] for name, d in rows])


def mv_bins(mv: np.ndarray, pref: np.ndarray, deltas: dict[str, np.ndarray]) -> list[dict]:
    """The deltas and preferences by bins of the deck's average nonland MV."""
    bins = []
    for b in quantile_bins(mv, *MV_BINS):
        sel = b.sel
        bins.append({
            "lo": b.lo, "hi": b.hi,
            "n": int(sel.sum()), "mean_mv": float(mv[sel].mean()),
            "mean_d24": float(deltas["d24"][sel].mean()),
            "mean_d22": float(deltas["d22"][sel].mean()),
            "mean_d24_rand": float(deltas["d24_rand"][sel].mean()),
            "mean_d22_rand": float(deltas["d22_rand"][sel].mean()),
            "pref_shares": [float((pref[sel] == k).mean()) for k in range(3)],
        })
    print("\n### Delta by deck curve (avg nonland MV bins)\n")
    print_table(["MV bin", "n", "mean MV", "mean d(24-23)", "mean d(22-23)",
                 "mean d(24r-23)", "pref 22/23/24"],
                [[f"[{r['lo']:.2f}, {r['hi']:.2f}]", r["n"], f"{r['mean_mv']:.2f}",
                  f"{r['mean_d24']:+.4f}", f"{r['mean_d22']:+.4f}", f"{r['mean_d24_rand']:+.4f}",
                  "/".join(f"{100 * x:.0f}" for x in r["pref_shares"])] for r in bins])
    return bins


def _print_count_vs_quality(deltas: dict[str, np.ndarray]) -> None:
    d22, d24, d22r, d24r = (deltas[k] for k in ("d22", "d24", "d22_rand", "d24_rand"))
    print("\n### Count effect vs card-quality effect\n")
    print("The random-card variants change the nonland card COUNT without choosing a "
          "good/bad card,\nso they isolate the scorer's raw count preference; "
          "the residual is what picking\nthe worst/best card by empirical "
          "label buys.\n")
    print_table(["step", "count effect (random card)", "quality effect (greedy - random)"],
                [["23 -> 22", f"{d22r.mean():+.4f}", f"{(d22 - d22r).mean():+.4f}"],
                 ["23 -> 24", f"{d24r.mean():+.4f}", f"{(d24 - d24r).mean():+.4f}"]])


def _print_verdict(slope: float, d24: np.ndarray) -> None:
    print(f"\npearson(avg nonland MV, d(24-23)) = {fmt(slope)}  "
          "(negative = high-curve decks want fewer nonland cards / more lands)")
    wants = (d24 > 0).mean()
    if wants > ALWAYS:
        print("The scorer wants a 24th nonland card in essentially every deck: its "
              "land-count opinion\nis unconditional, not curve-aware -- adding "
              "any playable body beats the 17th land.")
    elif wants < NEVER:
        print("The scorer never wants a 24th nonland card: it is unconditionally "
              "pro-land at this size.")


def probe_b(scoring: Scoring, pairs: list[AlignedPair]) -> dict:
    banner("B -- LAND-COUNT OPINION (H-landcount)")
    if not pairs:
        print("no usable pairs")
        return {}

    lists = variants(pairs)
    print(f"scoring {len(lists)} variants over {len(pairs)} decks "
          f"({len(VARIANTS)} per deck) ...")
    vs = VariantScores.of(scoring.score_lists(lists))
    deltas = vs.deltas()
    pref = vs.pref
    _print_preference(pref)
    _print_deltas(deltas)
    mv = np.array([r.avg_nonland_mv for r in pairs])
    bins = mv_bins(mv, pref, deltas)
    _print_count_vs_quality(deltas)
    d22, d24, d22r, d24r = (deltas[k] for k in ("d22", "d24", "d22_rand", "d24_rand"))
    slope = pearson(mv, d24)
    _print_verdict(slope, d24)

    return {
        "n_decks": len(pairs),
        "pref_shares": {lb: float((pref == k).mean()) for k, lb in enumerate(LABELS)},
        "pref_counts": {lb: int((pref == k).sum()) for k, lb in enumerate(LABELS)},
        "deltas": {name: _delta_summary(d) for name, d in deltas.items()},
        "score_means": vs.means(),
        "mv_bins": bins,
        "pearson_mv_d24": slope,
        "pearson_mv_d22": pearson(mv, d22),
        "count_effect": {"d22_rand": float(d22r.mean()),
                         "d24_rand": float(d24r.mean())},
        "quality_effect": {"d22_minus_rand": float((d22 - d22r).mean()),
                           "d24_minus_rand": float((d24 - d24r).mean())},
    }
