"""Join rarity (MTGJSON) onto the label table and test rarity gradients (read-only).

Reads ``labels_joined.csv`` from ``label_probe.py``.
"""
import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.stats import LinearFit, ols

RANK = {"common": 0, "uncommon": 1, "rare": 2, "mythic": 3}
RARITY_LETTERS = ["C", "U", "R", "M"]
MIN_CELL = 21          # cards in a rarity row or cell, for its means
N_BINS = [(200, 500), (500, 1000), (1000, 3000), (3000, 100000)]
OLS_FEATURES = ["mv", "power", "tough", "creature", "rar_min", "kw_flying", "removal",
                "counter", "draw", "artifact", "instant", "sorcery", "pips", "colors"]
OLS_NAMES = ["const", "mv", "power", "tough", "creature", "rarity", "flying", "removal",
             "counter", "draw", "artifact", "instant", "sorcery", "pips", "colors"]


def set_cards(info: dict | list) -> list[dict]:
    """A set's cards (MTGJSON sets are objects; a bare list is taken as the cards)."""
    return info if isinstance(info, list) else info.get("cards", [])


def printings(data: dict) -> Iterator[tuple[str, int]]:
    """``(name, rarity rank)`` of every printing with a name and a ranked rarity."""
    for c in (c for info in data.get("data", {}).values() for c in set_cards(info)):
        n = c.get("name", "")
        r = c.get("rarity", "")
        if n and r in RANK:
            yield n, RANK[r]


def rarity_range(all_printings: Path) -> dict[str, list[int]]:
    """Per card name, the lowest and highest rarity it was ever printed at (the
    lowest is the limited-relevant one)."""
    with open(all_printings, encoding="utf-8") as f:
        data = json.load(f)
    best: dict[str, list[int]] = {}
    for n, r in printings(data):
        lo, hi = best.get(n, (r, r))
        best[n] = [min(lo, r), max(hi, r)]
    return best


def print_fit(fit: LinearFit, header: str) -> None:
    print(header.format(n=fit.n, r2=fit.r2))
    for n_, b, s_, t in zip(OLS_NAMES, fit.beta, fit.se, fit.t):
        print(f"  {n_:10s} beta={b:+.5f}  se={s_:.5f}  t={t:+.1f}")


def print_by_rarity(d: pd.DataFrame) -> None:
    print("\n--- by min-rarity (all nonland cards, n>=200) ---")
    for r, lab in enumerate(RANK):
        s = d[(d.rar_min == r) & (d.land == 0)]
        if len(s) >= MIN_CELL:
            print(f"{lab:9s} n={len(s):5d} sp={s.sp.mean():+.4f} pr={s.pr.mean():.3f} "
                  f"cl={s.cl.mean():+.4f} mv={s.mv.mean():.2f} creat={s.creature.mean():.2f}")


def cell(s: pd.DataFrame, lab: str) -> str:
    return f"{lab}:{s.sp.mean():+.4f}(n={len(s)})" if len(s) >= MIN_CELL else f"{lab}:--"


def print_cells(d: pd.DataFrame, kind: str, mvs: list[int], mask: pd.Series) -> None:
    """Mean score_play per rarity in each mana-value cell of the masked cards."""
    for mv in mvs:
        cells = [cell(d[(d.rar_min == r) & mask & (d.mv == mv)], lab)
                 for r, lab in enumerate(RARITY_LETTERS)]
        print(f"{kind} MV{mv}: " + "  ".join(cells))


def print_gradients(d: pd.DataFrame) -> None:
    print_by_rarity(d)
    print("\n--- rarity gradient within creature x MV cells ---")
    print_cells(d, "creature", [2, 3, 4, 5, 6], d.creature == 1)
    print("\n--- rarity gradient, noncreature spells ---")
    print_cells(d, "noncreature", [2, 3, 4], (d.creature == 0) & (d.land == 0))


def print_regressions(d: pd.DataFrame) -> None:
    print(f"\n--- OLS: sp ~ {' + '.join(OLS_NAMES[1:])} (n>=200, nonland) ---")
    sub = d[(d.land == 0)].dropna(subset=["sp", "mv", "creature", "rar_min"]).copy()
    sub["power"] = sub.power.fillna(0)
    sub["tough"] = sub.tough.fillna(0)
    X = np.column_stack([np.ones(len(sub)), sub[OLS_FEATURES].to_numpy(float)])
    print_fit(ols(X, sub.sp.to_numpy(float)), "N={n} R2={r2:.3f}")
    print("\n--- same OLS for played_rate ---")
    print_fit(ols(X, sub.pr.to_numpy(float)), "R2={r2:.3f}")


def print_reliability(d: pd.DataFrame) -> None:
    print("\n--- split-half style: label reliability by observation count ---")
    for lo, hi in N_BINS:
        s = d[(d.n >= lo) & (d.n < hi)]
        print(f"n in [{lo},{hi}): cards={len(s):5d} sd(sp)={s.sp.std():.4f} "
              f"mean|sp|={s.sp.abs().mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True,
                    help="labels_joined.csv, written by label_probe.py.")
    ap.add_argument("--all-printings", type=Path, required=True,
                    help="MTGJSON AllPrintings.json.")
    args = ap.parse_args()
    df = pd.read_csv(args.labels)
    best = rarity_range(args.all_printings)
    print("mtgjson names:", len(best))
    df["rar_min"] = df.name.map(lambda n: best.get(n, [np.nan, np.nan])[0])
    df["rar_max"] = df.name.map(lambda n: best.get(n, [np.nan, np.nan])[1])
    d = df[df.rar_min.notna() & df.sp.notna()].copy()
    print("joined w/ rarity:", len(d))
    print_gradients(d)
    print_regressions(d)
    print_reliability(d)


if __name__ == "__main__":
    main()
