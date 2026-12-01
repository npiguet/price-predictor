"""T6 P4, replication invariance (mean vs sum pooling): each deck against
itself repeated k times, and decks of k identical copies of one mid-quality
card."""

from __future__ import annotations

from itertools import islice

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import spearman
from scorer_probes.t6_mechanism_parts.common import Ctx, DeckSample

REPLICATION_KS = [2, 3]
COPY_KS = [1, 5, 10, 23]
MID_SCORE_RANGE = (0.05, 0.15)   # shrunk_score_play window for the k-copies probe


def replication_rows(ctx: Ctx, which: list[int], ref: np.ndarray) -> list[dict]:
    """Per k, how far the scores of the decks repeated k times move from ``ref``."""
    base = ctx.mats(which)
    rows = []
    for k in REPLICATION_KS:
        s = ctx.score([np.repeat(m, k, axis=0) for m in base])
        rows.append({"k": k, "mean_abs_dscore": float(np.abs(s - ref).mean()),
                     "max_abs_dscore": float(np.abs(s - ref).max()),
                     "mean_signed_dscore": float((s - ref).mean()),
                     "spearman_vs_base": spearman(s, ref)})
    return rows


def print_replication(rep_rows: list[dict], ref: np.ndarray) -> None:
    print_table(["k", "mean abs dScore", "max abs dScore", "spearman vs D",
                 "mean dScore (signed)"],
                [[r["k"], fmt(r["mean_abs_dscore"], 5), fmt(r["max_abs_dscore"], 5),
                  fmt(r["spearman_vs_base"]), fmt(r["mean_signed_dscore"], 5)]
                 for r in rep_rows])
    print(f"\n(score std over these decks = {fmt(ref.std(), 4)}; a pure-mean "
          "pooler is exactly replication-invariant, so dScore ~ 0 means the "
          "network cannot count copies.)")


def in_mid_range(label: dict) -> bool:
    q = label.get("shrunk_score_play")
    return q is not None and MID_SCORE_RANGE[0] <= q <= MID_SCORE_RANGE[1]


def mid_score_cards(ctx: Ctx, n_cards: int) -> list[str]:
    """Up to ``n_cards`` embeddable cards inside ``MID_SCORE_RANGE``, most
    in-deck wins first."""
    wr = ctx.labels
    cands = sorted((n for n, r in wr.items() if in_mid_range(r)),
                   key=lambda n: -(wr[n].get("wins_when_in_deck") or 0.0))
    return list(islice((n for n in cands if ctx.bank.card_ok(n)), n_cards))


def print_copies(picked: list[str], cs: np.ndarray, wr: dict) -> None:
    ks = [f"k={k}" for k in COPY_KS]
    print_table(["card", "shrunk_score_play"] + ks + ["spread"],
                [[n, fmt(wr[n]["shrunk_score_play"], 3)] + [fmt(v, 3) for v in row]
                 + [fmt(row.max() - row.min())] for n, row in zip(picked, cs)])
    print()
    print_table(["stat"] + ks,
                [["mean over cards"] + [fmt(v, 3) for v in cs.mean(axis=0).tolist()],
                 ["std over cards"] + [fmt(v, 3) for v in cs.std(axis=0)]])
    print("\nmean |s(k) - s(1)| over cards: " +
          ", ".join(f"k={k}: {fmt(np.abs(cs[:, j] - cs[:, 0]).mean(), 4)}"
                    for j, k in enumerate(COPY_KS)))
    print("(flat rows = pure mean pooling: the model sees 23 copies of a card "
          "exactly as it sees one copy.)")


def copy_decks(ctx: Ctx, picked: list[str]) -> tuple[dict, list]:
    """Per picked card, the scores of k identical copies for every ``COPY_KS``,
    reported; and the mean over cards per k."""
    lo, hi = MID_SCORE_RANGE
    print(f"\n### P4b -- decks of k identical copies "
          f"({len(picked)} cards with shrunk_score_play in [{lo}, {hi}])\n")
    if not picked:
        print("_no mid-quality cards resolved_")
        return {}, []
    mats = [np.repeat(ctx.bank.emb[n][None, :], k, axis=0)
            for n in picked for k in COPY_KS]
    cs = ctx.score(mats).reshape(len(picked), len(COPY_KS))
    print_copies(picked, cs, ctx.labels)
    return ({n: dict(zip(map(str, COPY_KS), row.tolist())) for n, row in zip(picked, cs)},
            cs.mean(axis=0).tolist())


def probe4(ctx: Ctx, sample: DeckSample, n_decks: int, n_cards: int) -> dict:
    banner("## P4 -- replication invariance (mean vs sum pooling)")
    which, ref = sample.head(n_decks)

    print(f"\n### P4a -- deck replication D vs D(x)k on {len(which)} decks\n")
    rep_rows = replication_rows(ctx, which, ref)
    print_replication(rep_rows, ref)

    picked = mid_score_cards(ctx, n_cards)
    copy_scores, copy_mean = copy_decks(ctx, picked)
    return {"replication": rep_rows, "n_decks": len(which),
            "copy_ks": COPY_KS, "copy_cards": picked,
            "copy_scores": copy_scores, "copy_mean_by_k": copy_mean,
            "mid_score_range": list(MID_SCORE_RANGE)}
