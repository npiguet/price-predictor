"""R17 follow-up — the MLM-neighbourhood test, purged of its mechanical term.

Regressing (pred − y) on (nb_mean − y) is biased: both sides carry −y, so the
slope is positive even for a prediction that ignores the neighbourhood. The
honest question is whether ``nb_mean`` adds anything to ``pred`` **once the
card's own label is controlled for**, so that is what this fits.

``--neighbours embedding`` (the default) takes each card's k=10 neighbourhood
by cosine in the encoder's own embedding, as ``s_r17`` saved it, and also
reports the naive slope against its mechanical nulls; writes ``s_r17b.json``.
That metric risks reading the encoder's smoothing back off itself, so
``--neighbours bow`` rebuilds the neighbourhood from a plain bag-of-tokens
cosine over the converted text — a metric the encoder had no hand in — and
re-runs the controlled regression; writes ``s_r17c.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import probe_lib as pl
import s_common as S
from _lib.jsonio import write_json
from _lib.probe_run import run_probe
from _lib.stats import wls

K = 10
BOW_CACHE_NAME = "s_r17c_bow_neighbours.npy"
HEADS = ("score_play", "played_rate")
# A rare mechanic: a keyword or phrase flag on at least RARE_MIN and fewer than RARE_MAX cards.
RARE_MIN = 20
RARE_MAX = 200
# The thin- and the well-observed strata's n_in_deck bounds, and the fewest rows a
# controlled regression is fitted on.
THIN_N_IN_DECK = 200
WELL_OBSERVED_N_IN_DECK = 2000
MIN_ROWS = 60


def bow_neighbours(join, vocab_path: Path, cache: Path) -> np.ndarray:
    """k nearest cards by cosine over log-scaled bag-of-token counts (cached in ``cache``)."""
    if cache.exists():
        return np.load(cache)
    tok = pl.load_tokenizer(vocab_path)
    seqs = [tok.tokenize_to_ids(t) for t in join["text"]]
    vocab = sorted({t for s in seqs for t in s})
    index = {t: i for i, t in enumerate(vocab)}
    M = np.zeros((len(seqs), len(vocab)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for t, c in Counter(s).items():
            M[r, index[t]] = c
    M = np.log1p(M)
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    nb = S.top_k_cosine(M, K, chunk=512)
    np.save(cache, nb)
    print(f"bag-of-tokens vocab: {len(vocab)}", flush=True)
    return nb


def main() -> int | None:
    ap = pl.probe_parser(__doc__.split("\n\n")[0])
    pl.add_encoder_arguments(ap, checkpoint=False)
    ap.add_argument("--s-r17-neighbours", type=Path, required=True,
                    help="s_r17_neighbours.npy, the embedding neighbourhood s_r17.py saved.")
    ap.add_argument("--neighbours", choices=("embedding", "bow"), default="embedding")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


@dataclass(frozen=True)
class Fit:
    """One probe set's prediction of a head and the rows it is read on: ``tag`` names both."""

    tag: str
    pred: np.ndarray
    rows: np.ndarray


def fits(fr: S.ProbeFrame, head: str) -> tuple[Fit, Fit]:
    """The fidelity prediction over every card, the honest one over the val cards."""
    return (Fit("fidelity/all", np.asarray(fr.pred_f[head], float), np.ones(len(fr), bool)),
            Fit("honest/val", np.asarray(fr.pred_h[head], float), fr.val))


@dataclass(frozen=True)
class HeadNeighbourhood:
    """One head's label, weight and labelled rows, and the label's neighbourhood mean."""

    head: str
    y: np.ndarray
    w: np.ndarray
    have: np.ndarray
    nb_mean: np.ndarray


def head_neighbourhoods(fr: S.ProbeFrame, nb_idx: np.ndarray) -> list[HeadNeighbourhood]:
    out = []
    for head in HEADS:
        y, w, have = fr.label(head)
        out.append(HeadNeighbourhood(head, y, w, have, S.neighbour_mean(y, nb_idx)))
    return out


def rare_cards(fr: S.ProbeFrame) -> np.ndarray:
    """The cards carrying any rare-mechanic keyword or phrase flag."""
    rare = {c: fr.num(c, 0) > 0 for c in fr.join.columns if c.startswith(("kw_", "ph_"))}
    return np.any(np.stack([v for v in rare.values() if RARE_MIN <= v.sum() < RARE_MAX]), 0)


@dataclass(frozen=True)
class Controlled:
    """How a neighbourhood's controlled-regression rows are spelled: the
    well-observed stratum's name, and whether each row ends with the R² gain."""

    well_observed: str
    r2_gain: bool


def controlled_row(hn: HeadNeighbourhood, fit: Fit, subset: tuple[str, np.ndarray],
                   style: Controlled) -> list | None:
    """The prediction regressed on the label, then on the label and the
    neighbourhood mean, over one subset of cards; None when it is too thin."""
    sub_name, sub = subset
    m = hn.have & np.isfinite(hn.nb_mean) & sub & fit.rows
    if m.sum() < MIN_ROWS:
        return None
    p, w = fit.pred[m], hn.w[m]
    one = np.ones(int(m.sum()))
    XA = np.column_stack([one, hn.y[m]])
    XB = np.column_stack([one, hn.y[m], hn.nb_mean[m]])
    fA, fB = wls(XA, p, w), wls(XB, p, w)
    r2A = pl.r_squared(p, XA @ fA.beta, w)
    r2B = pl.r_squared(p, XB @ fB.beta, w)
    return ([hn.head, fit.tag, sub_name, int(m.sum()),
             f"{fA.beta[1]:+.3f}", f"{fB.beta[1]:+.3f}", f"{fB.beta[2]:+.3f}",
             f"{fB.se[2]:.3f}", f"{fB.t[2]:+.1f}", f"{r2A:.4f}", f"{r2B:.4f}"]
            + ([f"{r2B - r2A:+.4f}"] if style.r2_gain else []))


def controlled_rows(fr: S.ProbeFrame, nb_idx: np.ndarray, style: Controlled) -> list[list]:
    """:func:`controlled_row` for each head, both fits and every stratum of cards."""
    n_in = fr.num("n_in_deck")
    subsets = (("all cards", np.ones(len(fr), bool)),
               ("rare-mechanic cards", rare_cards(fr)),
               (f"n_in_deck < {THIN_N_IN_DECK}", n_in < THIN_N_IN_DECK),
               (style.well_observed, n_in >= WELL_OBSERVED_N_IN_DECK))
    rows = [controlled_row(hn, fit, subset, style)
            for hn in head_neighbourhoods(fr, nb_idx)
            for fit, subset in product(fits(fr, hn.head), subsets)]
    return [row for row in rows if row is not None]


def run(args: argparse.Namespace) -> None:
    if args.neighbours == "bow":
        run_bow(args)
    else:
        run_embedding(args)


def run_embedding(args: argparse.Namespace) -> None:
    """The embedding neighbourhood: its tightness, the controlled regression and
    the naive slope against its nulls, into ``s_r17b.json``."""
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    nb_idx = np.load(args.s_r17_neighbours)
    Xn = fr.emb / np.linalg.norm(fr.emb, axis=1, keepdims=True)
    nb_cos = np.array([float(Xn[i] @ Xn[nb_idx[i]].mean(0)) for i in range(len(Xn))])
    out = {"n_rare_cards": int(rare_cards(fr).sum()),
           "mean_cosine_to_neighbour_centroid": float(nb_cos.mean()),
           "p10_cosine": float(np.quantile(nb_cos, 0.1))}
    out["neighbourhood_controlled"] = controlled_rows(
        fr, nb_idx, Controlled(f"n_in_deck ≥ {WELL_OBSERVED_N_IN_DECK}", r2_gain=True))
    out["naive_slope_vs_null"] = naive_slopes(fr, nb_idx)
    write_json(args.out_dir / "s_r17b.json", out, indent=1)
    print(json.dumps(out, indent=1, default=float))


def run_bow(args: argparse.Namespace) -> None:
    """The bag-of-tokens neighbourhood: its overlap with the embedding one and
    the controlled regression, into ``s_r17c.json``."""
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args), text=True)
    nb_emb = np.load(args.s_r17_neighbours)
    nb_idx = bow_neighbours(fr.join, args.vocab_path, args.out_dir / BOW_CACHE_NAME)
    overlap = np.mean([len(set(nb_idx[i]) & set(nb_emb[i])) / K for i in range(len(nb_idx))])
    out: dict = {"k": K, "mean_overlap_with_embedding_neighbourhood": float(overlap)}
    rows = controlled_rows(
        fr, nb_idx, Controlled(f"n_in_deck >= {WELL_OBSERVED_N_IN_DECK}", r2_gain=False))
    out["controlled"] = rows
    write_json(args.out_dir / "s_r17c.json", out, indent=1)
    for r in rows:
        print(" | ".join(str(x) for x in r))
    print("overlap", out["mean_overlap_with_embedding_neighbourhood"])


def naive_slopes(fr: S.ProbeFrame, nb_idx: np.ndarray) -> list[list]:
    """The naive (biased) slope and its mechanical nulls, for the record."""
    rows = []
    for hn in head_neighbourhoods(fr, nb_idx):
        for fit in fits(fr, hn.head):
            rows.append(naive_slope_row(hn, fit))
    return rows


def naive_slope_row(hn: HeadNeighbourhood, fit: Fit) -> list:
    """The naive slope of one fit and its two mechanical nulls."""
    y, w = hn.y, hn.w
    m = hn.have & np.isfinite(hn.nb_mean) & fit.rows
    p = fit.pred
    X = np.column_stack([np.ones(int(m.sum())), hn.nb_mean[m] - y[m]])
    observed = wls(X, p[m] - y[m], w[m]).beta
    # null 1: the prediction replaced by the corpus mean
    mu = np.average(y[m], weights=w[m])
    to_mean = wls(X, mu - y[m], w[m]).beta
    # null 2: a label-preserving permutation of the prediction
    ps = p[m].copy()
    np.random.default_rng(0).shuffle(ps)
    permuted = wls(X, ps - y[m], w[m]).beta
    return [hn.head, fit.tag, int(m.sum()), f"{observed[1]:+.3f}",
            f"{to_mean[1]:+.3f}", f"{permuted[1]:+.3f}"]


if __name__ == "__main__":
    sys.exit(main())
