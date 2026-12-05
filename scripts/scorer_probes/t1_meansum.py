"""T1: mean-vs-sum mechanism + land-add deltas (H46 / H5 / H53).

Takes (pool, deck) pairs from the gen-4 corpus, and for every card still left
in the pool asks the scorer what *adding* that card to the deck does:

    delta_add(c) = score(D + c) - score(D)

A **sum-like** scorer gives delta_add ~ f(q(c)) alone: good cards always help.
A **mean-like** scorer gives delta_add ~ (q(c) - qbar(D)) / (n+1): the same card
helps a weak deck and hurts a strong one. The regression, the strong/weak
context table, and the sign-disagreement fractions below separate the two.

The land subset answers H5: would deck search ever add a dual land, i.e.
is delta_add of an on-color land ever positive (and how does it compare to the
best nonland cards still in the pool)?

Writes t1_add_deltas.csv (one row per context x candidate) and prints the
analysis. Read-only w.r.t. the repo and the Y: drive.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.csvio import write_csv
from _lib.markdown import banner
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import mean_se
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import CardBook, CardInfo, Context, ContextStream, Preset

OUT_NAME = "t1_add_deltas.csv"
SEED = 42
SIZES = {"contexts": Preset(400, 20), "device": Preset(None, "cpu")}
LAND_CLASSES = ("on_color_land", "off_color_land", "colorless_land")


def sample_contexts(book: CardBook, corpus: pl.ContextCorpus, n_ctx: int,
                    rng: random.Random) -> list[Context]:
    """(pool, deck) pairs spread over distinct sets, fully resolvable."""
    stream = ContextStream(book, corpus, rng)
    out = list(islice(stream, n_ctx))
    print(f"sampled {len(out)} contexts over {len({c.set_code for c in out})} sets "
          f"({stream.skipped} skipped as unresolvable)", flush=True)
    return out


def report_fit(tag: str, x, y) -> None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        print(f"  {tag:<34} n={x.size} (too few)")
        return
    r, p = stats.pearsonr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    print(f"  {tag:<34} n={x.size:>6}  r={r:+.4f} (p={p:.2e})  "
          f"slope={slope:+.5f}  intercept={intercept:+.6f}  resid_sd={resid.std():.5f}")


# ── the adds ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Add:
    """Deck ``ci`` of the contexts with ``card`` added; None for the deck itself."""

    ci: int
    card: str | None


def candidates(ctx: Context, max_cand: int, rng: random.Random) -> list[str]:
    """The context's distinct leftover pool cards (copies score alike), at most
    ``max_cand`` of them, drawn at random."""
    cands = sorted(ctx.avail)
    if len(cands) > max_cand:
        cands = sorted(rng.sample(cands, max_cand))
    return cands


class AddScorer:
    """Every context's deck and its deck-plus-one-candidate variants, scored in one pass."""

    def __init__(self, book: CardBook, contexts: list[Context], max_cand: int,
                 rng: random.Random):
        self.book = book
        self.base_mats = [np.stack([book.get(n).emb for n in ctx.deck]) for ctx in contexts]
        self.adds: list[Add] = []
        for ci, ctx in enumerate(contexts):
            self.adds.append(Add(ci, None))
            self.adds.extend(Add(ci, c) for c in candidates(ctx, max_cand, rng))

    def matrix(self, i: int) -> np.ndarray:
        add = self.adds[i]
        base = self.base_mats[add.ci]
        if add.card is None:
            return base
        return np.concatenate([base, self.book.get(add.card).emb[None, :]], axis=0)

    def scores(self, probe: pl.Probe) -> np.ndarray:
        print(f"scoring {len(self.adds)} decks ({len(self.base_mats)} bases + adds)...",
              flush=True)
        return probe.score_streaming(len(self.adds), self.matrix, label="t1")


def land_class(info: CardInfo, main: set[str]) -> str:
    """Which kind of land the card is to a deck of ``main`` colours ("" for a nonland card)."""
    if not info.is_land:
        return ""
    if info.produces & main:
        return "on_color_land"
    return "off_color_land" if info.produces else "colorless_land"


def deck_qbar(book: CardBook, deck: list[str]) -> float:
    """The mean label of the deck's labelled nonland cards, NaN when none is."""
    qs = [book.get(n).q for n in deck if not book.get(n).is_land]
    qs = [q for q in qs if q is not None]
    return float(np.mean(qs)) if qs else float("nan")


@dataclass(frozen=True)
class Base:
    """A context's deck as every one of its add rows reports it."""

    ctx: Context
    s0: float
    qbar: float


def add_row(base: Base, info: CardInfo, score: float) -> dict:
    main = set(base.ctx.main)
    return {
        "context_id": base.ctx.cid,
        "set_code": base.ctx.set_code,
        "n": len(base.ctx.deck),
        "s0": round(float(base.s0), 6),
        "qbar": round(base.qbar, 6) if np.isfinite(base.qbar) else "",
        "card": info.name,                      # candidate card NAME
        "q": "" if info.q is None else round(float(info.q), 6),
        "is_land": int(info.is_land),
        "is_creature": int(info.is_creature),
        "hybrid": int(info.hybrid),
        "is_multiface": int(info.is_multiface),
        "on_color": int(info.colors <= main),
        "mv": info.mv,
        "land_class": land_class(info, main),
        "main_colors": "".join(sorted(main)),
        "score": round(float(score), 6),
        "delta_add": round(float(score - base.s0), 6),
    }


def add_delta_rel(rows: list[dict]) -> None:
    """Adding a 24th card carries a large constant size penalty that swamps the
    per-card quality signal. delta_rel removes each context's own mean delta,
    isolating "which card is relatively best to add here"."""
    by_ctx: dict[int, list[float]] = {}
    for r in rows:
        by_ctx.setdefault(r["context_id"], []).append(r["delta_add"])
    ctx_mean = {c: float(np.mean(v)) for c, v in by_ctx.items()}
    for r in rows:
        r["delta_rel"] = round(r["delta_add"] - ctx_mean[r["context_id"]], 6)


def build_rows(probe: pl.Probe, book: CardBook, contexts: list[Context],
               scorer: AddScorer) -> list[dict]:
    """One row per (context, candidate); scores base + all adds in one pass."""
    scores = scorer.scores(probe)
    bases = {add.ci: Base(contexts[add.ci], scores[i], deck_qbar(book, contexts[add.ci].deck))
             for i, add in enumerate(scorer.adds) if add.card is None}
    rows = [add_row(bases[add.ci], book.get(add.card), scores[i])
            for i, add in enumerate(scorer.adds) if add.card is not None]
    add_delta_rel(rows)
    return rows


# ── the analysis ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class QBucket:
    """Candidates whose label q lies in [lo, hi), or [lo, hi] when ``closed``."""

    label: str
    lo: float
    hi: float
    closed: bool = False

    def select(self, q: np.ndarray) -> np.ndarray:
        upper = (q <= self.hi) if self.closed else (q < self.hi)
        return np.isfinite(q) & (q >= self.lo) & upper


Q_BUCKETS = (QBucket("decent  q in [.05,.15]", 0.05, 0.15, closed=True),
             QBucket("good    q in [.02,.05)", 0.02, 0.05),
             QBucket("filler  q in [-.02,.02)", -0.02, 0.02),
             QBucket("bad     q < -.02", -9.0, -0.02))


def blank_nan(rows: list[dict], key: str) -> np.ndarray:
    """A column whose blank cells read as NaN."""
    return np.array([r[key] if r[key] != "" else np.nan for r in rows], dtype=np.float64)


def column(rows: list[dict], key: str, dtype=np.float64) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=dtype)


@dataclass(frozen=True)
class Columns:
    """The add rows as arrays."""

    d: np.ndarray        # delta_add
    dr: np.ndarray       # delta_rel
    q: np.ndarray
    qbar: np.ndarray
    s0: np.ndarray
    is_land: np.ndarray
    n_cards: np.ndarray
    mv: np.ndarray
    land_class: np.ndarray

    @classmethod
    def of(cls, rows: list[dict]) -> Columns:
        return cls(d=column(rows, "delta_add"), dr=column(rows, "delta_rel"),
                   q=blank_nan(rows, "q"), qbar=blank_nan(rows, "qbar"), s0=column(rows, "s0"),
                   is_land=column(rows, "is_land", bool), n_cards=column(rows, "n"),
                   mv=column(rows, "mv"), land_class=np.array([r["land_class"] for r in rows]))


def print_overall(c: Columns) -> None:
    m, se, n = mean_se(c.d)
    print(f"\ndelta_add overall: mean={m:+.5f} +/- {se:.5f} (n={n})  "
          f"frac>0={float((c.d > 0).mean()):.3f}  "
          f"median={np.median(c.d):+.5f}  sd={c.d.std():.5f}")
    print(f"deck size n: {int(c.n_cards.min())}..{int(c.n_cards.max())}   "
          f"base score s0: {c.s0.min():.3f}..{c.s0.max():.3f}")


def print_mechanism(c: Columns) -> None:
    print("\n-- 1. MECHANISM: raw quality vs mean-centered quality --------------")
    report_fit("delta_add ~ q(c)", c.q, c.d)
    report_fit("delta_add ~ (q(c) - qbar(D))", c.q - c.qbar, c.d)
    report_fit("delta_add ~ (q-qbar)/(n+1)", (c.q - c.qbar) / (c.n_cards + 1.0), c.d)
    print("  [mean-like => centered fits better and intercept ~ 0;"
          " sum-like => raw q fits and deltas are mostly > 0 for q>0]")
    print("  -- same fits on delta_rel (context's own mean delta removed, so the")
    print("     constant 'one more card' size penalty cannot mask the q signal):")
    report_fit("delta_rel ~ q(c)", c.q, c.dr)
    report_fit("delta_rel ~ (q(c) - qbar(D))", c.q - c.qbar, c.dr)
    report_fit("delta_rel ~ mv(c)", c.mv, c.dr)
    report_fit("delta_rel ~ is_land(c)", c.is_land.astype(float), c.dr)


def context_strength(rows: list[dict]) -> np.ndarray:
    """Each row's context as "weak", "mid" or "strong" by its base score's tercile."""
    ctx_s0 = {r["context_id"]: r["s0"] for r in rows}
    lo_cut, hi_cut = np.percentile(np.array(sorted(ctx_s0.values())), [33.3333, 66.6667])
    print(f"  context s0 terciles: weak <= {lo_cut:.3f} < mid < {hi_cut:.3f} <= strong")
    bucket = {c: ("weak" if v <= lo_cut else "strong" if v >= hi_cut else "mid")
              for c, v in ctx_s0.items()}
    return np.array([bucket[r["context_id"]] for r in rows])


def print_key_table(c: Columns, strength: np.ndarray) -> None:
    for metric, arr in (("delta_add", c.d), ("delta_rel", c.dr)):
        print(f"  [{metric}]")
        print(f"  {'q(c) bucket':<24} {'strong ctx':>22} {'weak ctx':>22} {'strong-weak':>13}")
        for b in Q_BUCKETS:
            sel = b.select(c.q)
            ms, ss, ns = mean_se(arr[sel & (strength == "strong")])
            mw, sw, nw = mean_se(arr[sel & (strength == "weak")])
            print(f"  {b.label:<24} {ms:+.5f}+/-{ss:.5f} n={ns:<5} "
                  f"{mw:+.5f}+/-{sw:.5f} n={nw:<5} {ms - mw:+.5f}")
    print("  [sign flip across the strong/weak columns at fixed q = mean-like]")


def print_sign_disagreement(c: Columns) -> None:
    print("\n-- 3. SIGN DISAGREEMENT vs the deck mean ---------------------------")
    ok = np.isfinite(c.q) & np.isfinite(c.qbar)
    above = ok & (c.q > c.qbar)
    below = ok & (c.q < c.qbar)
    if above.sum():
        print(f"  q(c) > qbar(D) but delta_add < 0 : "
              f"{float((c.d[above] < 0).mean()):.3f}  (n={int(above.sum())})")
    if below.sum():
        print(f"  q(c) < qbar(D) but delta_add > 0 : "
              f"{float((c.d[below] > 0).mean()):.3f}  (n={int(below.sum())})")
    if ok.sum():
        agree = ((c.q[ok] > c.qbar[ok]) == (c.d[ok] > 0)).mean()
        print(f"  sign(q-qbar) == sign(delta_add)   : {float(agree):.3f}")


def print_land_classes(c: Columns) -> None:
    for cls in LAND_CLASSES:
        sel = c.land_class == cls
        m2, se2, n2 = mean_se(c.d[sel])
        frac = float((c.d[sel] > 0).mean()) if sel.sum() else float("nan")
        print(f"  {cls:<16} mean={m2:+.5f} +/- {se2:.5f}  n={n2:<5} frac(delta>0)={frac:.3f}")


def print_best_nonland_gap(c: Columns) -> None:
    nonland = ~c.is_land & np.isfinite(c.q)
    if nonland.sum() <= 10:
        return
    cut = np.percentile(c.q[nonland], 90)
    mb, seb, nb = mean_se(c.d[nonland & (c.q >= cut)])
    mo, _, _ = mean_se(c.d[c.land_class == "on_color_land"])
    print(f"  best-10% nonland cards (q >= {cut:.4f}) mean={mb:+.5f} +/- {seb:.5f} n={nb}")
    print(f"  on-color land  - best-10% nonland card gap = {mo - mb:+.5f}")


@dataclass
class PositiveAdds:
    """Per context: whether any add, and whether any land add, scores above the deck."""

    any_pos: dict[int, bool]
    land_pos: dict[int, bool]

    @classmethod
    def of(cls, rows: list[dict]) -> PositiveAdds:
        out = cls({}, {})
        for r in rows:
            cid, pos = r["context_id"], r["delta_add"] > 0
            out.any_pos[cid] = out.any_pos.get(cid, False) or pos
            if r["is_land"]:
                out.land_pos[cid] = out.land_pos.get(cid, False) or pos
        return out

    def report(self) -> None:
        n_ctx, n_with_land = len(self.any_pos), len(self.land_pos)
        print(f"  contexts with >=1 land candidate at delta_add > 0: "
              f"{sum(self.land_pos.values())}/{n_with_land} (of {n_ctx} contexts; "
              f"{n_ctx - n_with_land} had no land candidate)")
        print(f"  contexts with >=1 candidate (any type) at delta_add > 0: "
              f"{sum(self.any_pos.values())}/{n_ctx}")


def analyse(rows: list[dict]) -> None:
    c = Columns.of(rows)
    banner(f"T1  ADD-DELTA ANALYSIS   rows={len(rows)}  "
           f"contexts={len({r['context_id'] for r in rows})}")
    print_overall(c)
    print_mechanism(c)
    print("\n-- 2. KEY TABLE: same candidate quality, strong vs weak context ----")
    print_key_table(c, context_strength(rows))
    print_sign_disagreement(c)
    print("\n-- 4. LAND SUBSET (H5: would deck search ever add a dual?) ----------")
    print_land_classes(c)
    print_best_nonland_gap(c)
    PositiveAdds.of(rows).report()


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_context_corpus_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--smoke", action="store_true", help="20 contexts on CPU")
    ap.add_argument("--contexts", type=int, default=None, help="default 400; --smoke 20")
    ap.add_argument("--max-cand", type=int, default=40)
    ap.add_argument("--device", default=None, help="default: cuda when available; --smoke cpu")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    rng = random.Random(SEED)
    probe = pl.Probe.from_args(args, device=args.device)
    print(f"device={probe.device} contexts={args.contexts} max_cand={args.max_cand}", flush=True)
    book = CardBook.from_args(probe, args)

    contexts = sample_contexts(book, pl.ContextCorpus.from_args(args), args.contexts, rng)
    rows = build_rows(probe, book, contexts, AddScorer(book, contexts, args.max_cand, rng))

    out = args.out_dir / OUT_NAME
    write_csv(out, rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)

    analyse(rows)


if __name__ == "__main__":
    sys.exit(main())
