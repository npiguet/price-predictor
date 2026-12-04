"""T6 P5, the OOD envelope: where degenerate decks (truncated, all-land,
23 copies of a bomb) sit against the percentile band of the real decks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from scorer_probes.t6_mechanism_parts.common import Ctx, DeckSample

from sealed.domain import card_embedding_layout as layout

TRUNC_SIZES = [5, 10, 15, 20]
PERCENTILES = [1, 5, 25, 50, 75, 95, 99]
DECK_SLOTS = 23            # nonbasic cards of a degenerate deck (40 cards, 17 basics)
BOMB_PERCENTILE = 90       # bombs: the top decile of shrunk_play_score
N_BOMBS = 3
FIRST_BOMB = "Shivan Dragon"


def pct_rank(ref: np.ndarray, x: float) -> float:
    """Percentile of ``x`` within the reference distribution (mid-rank ties)."""
    return 100.0 * float((ref < x).mean() + 0.5 * (ref == x).mean())


def bombs(ctx: Ctx) -> tuple[list[str], float]:
    """``N_BOMBS`` embeddable cards, ``FIRST_BOMB`` then the top decile by
    in-deck wins, and the decile's threshold."""
    wr = ctx.labels
    scored = [(n, r["shrunk_play_score"]) for n, r in wr.items()
              if r.get("shrunk_play_score") is not None]
    thresh = float(np.percentile([v for _, v in scored], BOMB_PERCENTILE))
    top = sorted((n for n, v in scored if v >= thresh),
                 key=lambda n: -(wr[n].get("wins_when_in_deck") or 0.0))
    names = islice((n for n in dict.fromkeys([FIRST_BOMB] + top) if ctx.bank.card_ok(n)),
                   N_BOMBS)
    return list(names), thresh


def reference_band(ref: np.ndarray) -> dict[str, float]:
    """The real decks' score percentiles, reported."""
    pcts = {str(p): float(np.percentile(ref, p)) for p in PERCENTILES}
    print(f"\n### P5a -- reference band ({len(ref)} real decks)\n")
    print_table([f"p{p}" for p in PERCENTILES] + ["mean", "std"],
                [[fmt(pcts[str(p)], 3) for p in PERCENTILES]
                 + [fmt(ref.mean(), 3), fmt(ref.std(), 3)]])
    return pcts


def truncated_families(ctx: Ctx, which: list[int]) -> dict[str, np.ndarray]:
    """Per size n, the scores of the decks ``which`` cut to n random cards."""
    families = {}
    for n in TRUNC_SIZES:
        mats = [mat[ctx.rng.choice(len(mat), size=n, replace=False)]
                for mat in ctx.mats(which) if len(mat) >= n]
        if mats:
            families[f"truncated_{n}_cards"] = ctx.score(mats)
    return families


@dataclass(frozen=True)
class LandPool:
    """The nonbasic lands among the deck sample's distinct cards."""

    lands: list[str]
    n_sample_cards: int

    @classmethod
    def of(cls, ctx: Ctx, sample: DeckSample) -> LandPool:
        # Drawn from the cards of the deck sample only, so it does not depend on
        # which other probes ran (P1 registers thousands of extra match decks into
        # the same bank). Cards stay in the order the bank first met them, which
        # the seeded draw depends on.
        emb = ctx.bank.emb
        first_met = {n: i for i, n in enumerate(emb)}
        cards = sorted({c for i in sample.decks for c in ctx.bank.keys[i]}, key=first_met.get)
        return cls([c for c in cards if layout.is_land_embedding(emb[c])], len(cards))

    @property
    def with_replacement(self) -> bool:
        return len(self.lands) < DECK_SLOTS

    def decks(self, ctx: Ctx, n: int) -> list[np.ndarray]:
        """``n`` seeded all-land decks of ``DECK_SLOTS`` cards."""
        emb = ctx.bank.emb
        return [np.stack([emb[c] for c in ctx.rng.choice(self.lands, size=DECK_SLOTS,
                                                         replace=self.with_replacement)])
                for _ in range(n)]


def family_row(name: str, s: np.ndarray, ref: np.ndarray, pcts: dict[str, float]) -> dict:
    med = float(np.median(s))
    return {"family": name, "n": int(len(s)), "mean": float(s.mean()),
            "median": med, "min": float(s.min()), "max": float(s.max()),
            "pct_rank_of_median": pct_rank(ref, med),
            "frac_above_p99": float((s > pcts["99"]).mean()),
            "frac_below_p1": float((s < pcts["1"]).mean())}


def print_families(pool: LandPool, bomb_names: list[str], thresh: float,
                   fam_rows: list[dict]) -> None:
    print("\n### P5b-d -- degenerate families vs the real-deck band\n")
    print(f"nonbasic-land pool: {len(pool.lands)} distinct lands among the "
          f"{pool.n_sample_cards} distinct cards of the deck sample"
          f"{' (sampled WITH replacement: pool < 23)' if pool.with_replacement else ''}; "
          f"bombs: {', '.join(bomb_names) if bomb_names else '(none resolved)'} "
          f"(top-decile shrunk_play_score >= {fmt(thresh, 4)})")
    print()
    print_table(["family", "n", "mean", "median", "min", "max",
                 "pct-rank of median in real band"],
                [[r["family"], r["n"], fmt(r["mean"], 3), fmt(r["median"], 3),
                  fmt(r["min"], 3), fmt(r["max"], 3), f"{r['pct_rank_of_median']:.1f}"]
                 for r in fam_rows])
    print("\n(pct-rank 100 = the degenerate family scores above every real deck; "
          "a well-calibrated scorer should put all of these at the bottom.)")


def probe5(ctx: Ctx, sample: DeckSample, n_trunc: int, n_land_samples: int) -> dict:
    banner("## P5 -- OOD envelope")
    bomb_names, thresh = bombs(ctx)
    ref = sample.scores
    pcts = reference_band(ref)

    families = truncated_families(ctx, sample.decks[:n_trunc])
    pool = LandPool.of(ctx, sample)
    if pool.lands:
        families[f"{DECK_SLOTS}_nonbasic_lands"] = ctx.score(pool.decks(ctx, n_land_samples))
    for name in bomb_names:
        families[f"{DECK_SLOTS}x_{name}"] = ctx.score(
            [np.repeat(ctx.bank.emb[name][None, :], DECK_SLOTS, axis=0)])

    fam_rows = [family_row(name, s, ref, pcts) for name, s in families.items()]
    print_families(pool, bomb_names, thresh, fam_rows)
    return {"real_percentiles": pcts, "real_mean": float(ref.mean()),
            "real_std": float(ref.std()), "n_real": int(len(ref)),
            "families": fam_rows, "bombs": bomb_names,
            "n_nonbasic_lands_in_pool": len(pool.lands),
            "lands_sampled_with_replacement": bool(pool.with_replacement),
            "top_decile_threshold": thresh,
            "family_scores": {k: v.tolist() for k, v in families.items()}}
