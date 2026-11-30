"""C1 interactions (R10) — flying x size, deathtouch x trample, keyword count.

All three designs are layout-matched:

* **flying x size** is read two ways — as a pure within-line substitution
  ``vigilance -> flying`` on the C1 base cards (no line added or removed at
  all), and as an add-arm contrast on keywordless creatures where both arms
  add exactly one ``static:`` line, so the line-add artifact cancels.
* **deathtouch x trample** uses a 2x2 in which *every* arm adds exactly two
  ``static:`` lines in the same two slots; the interaction term
  ``(1,1)-(1,0)-(0,1)+(0,0)`` cancels the two control keywords and the
  layout artifact simultaneously.
* **the keyword-count ladder** adds 1..4 keyword lines; there is no neutral
  static line to control against, so each rung's marginal is reported
  against the previous rung and the shape is compared across two keyword
  orderings (strong-first vs weak-first).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402

CONTROL_A, CONTROL_B = "vigilance", "reach"
LADDER_STRONG = ["flying", "deathtouch", "haste", "lifelink"]
LADDER_WEAK = ["vigilance", "trample", "first strike", "menace"]
SIZE_BUCKETS = ["<=2", "3-4", "5-6", "7-8", "9+"]


def _bucket(total: np.ndarray) -> np.ndarray:
    edges = [0, 2, 4, 6, 8, 100]
    out = np.full(len(total), "", dtype=object)
    for lo, hi, lab in zip(edges[:-1], edges[1:], SIZE_BUCKETS):
        out[(total > lo) & (total <= hi)] = lab
    return out


def _flying_vs_vigilance_substitution(paths: pl.EncoderPaths, c1_raw: Path,
                                      power: np.ndarray, tough: np.ndarray) -> float:
    """(i.a) flying vs vigilance by body size, pure substitution (C1's raw arms,
    ``c1_raw``)."""
    with np.load(c1_raw, allow_pickle=True) as f:
        rows = f["rows"]
        sp = f["sp"]
        pr = f["pr"]
        kws = [str(x) for x in f["keywords"]]
    fi, vi = kws.index("flying"), kws.index("vigilance")
    d_sub = sp[:, fi] - sp[:, vi]
    d_sub_pr = pr[:, fi] - pr[:, vi]
    tot = power[rows] + tough[rows]
    buckets = _bucket(tot)
    sub_rows = []
    for lab in SIZE_BUCKETS:
        m = (buckets == lab) & np.isfinite(tot)
        if m.sum() < 15:
            continue
        sub_rows.append({"bucket": lab, "n": int(m.sum()),
                         **pl.mean_ci(d_sub[m], "flying_minus_vigilance_sp"),
                         "delta_pr": float(d_sub_pr[m].mean()),
                         "frac_pos": float((d_sub[m] > 0).mean())})
    pl.write_table(sub_rows, paths.out_dir / "c1b_flying_size_sub.csv")
    return float(np.polyfit(tot[np.isfinite(tot)], d_sub[np.isfinite(tot)], 1)[0])


def _add_keyword_rows(A: pl.Scored, bare: pl.Scored, arms: list[str]) -> list[dict]:
    vig = arms.index("vigilance")
    rows = []
    for ai, a in enumerate(arms):
        no_line = pl.mean_ci(A.sp[:, ai] - bare.sp, "vs_no_line_sp")
        rows.append({
            "keyword": a, "n": A.sp.shape[0],
            **pl.mean_ci(A.sp[:, ai] - A.sp[:, vig], "vs_vigilance_sp"),
            "vs_no_line_sp": no_line["vs_no_line_sp"],
            "nl_ci_lo": no_line["ci_lo"], "nl_ci_hi": no_line["ci_hi"],
            "vs_vigilance_pr": float((A.pr[:, ai] - A.pr[:, vig]).mean()),
            "vs_no_line_pr": float((A.pr[:, ai] - bare.pr).mean()),
            "off_manifold": float(A.off[:, ai].mean()),
        })
    return rows


def _flying_size_rows(A: pl.Scored, arms: list[str], tot_b: np.ndarray) -> list[dict]:
    bk = _bucket(tot_b)
    rows = []
    for lab in SIZE_BUCKETS:
        m = bk == lab
        if m.sum() < 15:
            continue
        d = A.sp[m, arms.index("flying")] - A.sp[m, arms.index("vigilance")]
        rows.append({"bucket": lab, "n": int(m.sum()),
                     "mean_PT_total": float(tot_b[m].mean()),
                     **pl.mean_ci(d, "flying_minus_vigilance_sp")})
    return rows


def _add_keyword(paths: pl.EncoderPaths,
                 C: cc.CardCorpus, keywordless: np.ndarray, rng: np.random.Generator) -> None:
    """(i.b) add-flying vs add-vigilance on keywordless creatures."""
    base = cc.sample_rows(keywordless, 1200, rng)
    arms = ["flying", "vigilance", "trample", "deathtouch", "lifelink", "defender"]
    texts = [cc.add_line(C.text[r], f"static: {a}") for r in base for a in arms]
    texts += [C.text[r] for r in base]           # the un-edited arm
    scored = pl.score_texts(paths, texts)
    A = scored[:len(base) * len(arms)].reshape(len(base), len(arms))
    bare = scored[len(base) * len(arms):]
    pl.write_table(_add_keyword_rows(A, bare, arms), paths.out_dir / "c1b_add_keyword.csv")
    pl.write_table(_flying_size_rows(A, arms, C.power[base] + C.toughness[base]),
                   paths.out_dir / "c1b_flying_size_add.csv")


def _dt_terms(M: np.ndarray) -> dict[str, np.ndarray]:
    return {"deathtouch": M[:, 1] - M[:, 0], "trample": M[:, 2] - M[:, 0],
            "both": M[:, 3] - M[:, 0],
            "interaction": M[:, 3] - M[:, 1] - M[:, 2] + M[:, 0]}


DT_LABELS = {"deathtouch": "deathtouch (vs control)", "trample": "trample (vs control)",
             "both": "both (vs control)",
             "interaction": "interaction (joint - sum of singles)"}


def _deathtouch_trample(paths: pl.EncoderPaths, C: cc.CardCorpus, keywordless: np.ndarray,
                        rng: np.random.Generator) -> dict:
    """(ii) deathtouch x trample 2x2."""
    tot = C.power + C.toughness
    mid = cc.sample_rows(keywordless & (C.n_abilities <= 1) & (tot >= 3) & (tot <= 10),
                         400, rng)
    # cells in order 00, 10, 01, 11
    cells = [(CONTROL_A, CONTROL_B), ("deathtouch", CONTROL_B),
             (CONTROL_A, "trample"), ("deathtouch", "trample")]
    Q = pl.score_arms(paths, mid, cells, lambda r, kk: cc.add_line(
        cc.add_line(C.text[r], f"static: {kk[0]}"), f"static: {kk[1]}"))
    pl.write_table([pl.contrast_row(pl.ArmDelta(v), lead={"term": DT_LABELS[k]})
                    for k, v in _dt_terms(Q.sp).items()], paths.out_dir / "c1b_dt_trample.csv")
    return {"dt_trample_off_manifold": float(Q.off.mean()),
            "dt_trample_pr": {k: float(v.mean()) for k, v in _dt_terms(Q.pr).items()}}


def _ladder_texts(text: str, order: list[str]) -> list[str]:
    """The card, then the card after each keyword of ``order`` is added in turn."""
    texts = [text]
    for k in order:
        text = cc.add_line(text, f"static: {k}")
        texts.append(text)
    return texts


def _ladder(paths: pl.EncoderPaths,
            C: cc.CardCorpus, keywordless: np.ndarray, rng: np.random.Generator) -> None:
    """(iii) keyword-count ladder."""
    lad = cc.sample_rows(keywordless, 500, rng)
    ladder_rows = []
    for order_name, order in (("strong-first", LADDER_STRONG),
                              ("weak-first", LADDER_WEAK)):
        ltexts = [t for r in lad for t in _ladder_texts(C.text[r], order)]
        L = pl.score_texts(paths, ltexts).reshape(len(lad), len(order) + 1)
        for rung in range(1, len(order) + 1):
            marg = L.sp[:, rung] - L.sp[:, rung - 1]
            ladder_rows.append({
                "order": order_name, "rung": rung, "added": order[rung - 1],
                "n": len(lad), **pl.mean_ci(marg, "marginal_sp"),
                "cumulative_sp": float((L.sp[:, rung] - L.sp[:, 0]).mean()),
                "marginal_pr": float((L.pr[:, rung] - L.pr[:, rung - 1]).mean()),
                "off_manifold": float(L.off[:, rung].mean()),
            })
    pl.write_table(ladder_rows, paths.out_dir / "c1b_ladder.csv")


def main() -> int | None:
    ap = pl.probe_parser(__doc__, encoder=True)
    ap.add_argument("--c1-pairwise-raw", type=Path, required=True,
                    help="c1_pairwise_raw.npz, C1's raw keyword-swap arms (c1_keywords.py).")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    C = cc.CardCorpus.of(pl.load_frame(paths, text=True))
    keywordless = (C.is_creature & np.isfinite(C.power) & np.isfinite(C.toughness)
                   & (C.kw_count == 0))
    out = {"flying_vs_vigilance_slope_per_PT_point":
           _flying_vs_vigilance_substitution(paths, args.c1_pairwise_raw,
                                             C.power, C.toughness)}
    rng = np.random.default_rng(3)
    _add_keyword(paths, C, keywordless, rng)
    out.update(_deathtouch_trample(paths, C, keywordless, rng))
    _ladder(paths, C, keywordless, rng)
    pl.write_summary(out, paths.out_dir / "c1b_summary.json")


if __name__ == "__main__":
    sys.exit(main())
