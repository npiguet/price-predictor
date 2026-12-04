"""T7 D2, Forge's own card annotations (forge_hints.csv) against the win-rate
labels: "borrowed human taste" (draft rankings) and "blacklist inheritance"
(AI:RemoveDeck cards against matched controls)."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import spearman

TASTE_LABELS = ("shrunk_play_score", "shrunk_played_rate", "shrunk_cast_lift")
BLACKLIST_LABELS = ("shrunk_play_score", "shrunk_played_rate")
CELL_LABEL = "shrunk_played_rate"     # the label whose matched cells are printed
MAX_MV_BUCKET = 7                     # mana values above share the top bucket


def load_hints(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def labelled(hints: dict[str, dict], wr: dict[str, dict], lab: str,
             needs: str) -> Iterator[tuple[dict, float]]:
    """``(hint, label)`` for each hinted card with a win-rate row, a non-empty
    ``needs`` column and a value for ``lab``."""
    for name, h in hints.items():
        r = wr.get(name)
        if r is None or h[needs] == "":
            continue
        v = r.get(lab)
        if v is not None:
            yield h, float(v)


def draft_taste(hints: dict[str, dict], wr: dict[str, dict]) -> dict[str, dict]:
    """Spearman of Forge's mean and best draft rank against each label."""
    print("\n### Borrowed human taste: Forge draft rank vs winnability labels\n")
    taste = {}
    for lab in TASTE_LABELS:
        xs, xb, ys = [], [], []
        for h, v in labelled(hints, wr, lab, "draft_rank"):
            xs.append(float(h["draft_rank"]))
            xb.append(float(h["draft_rank_best"]))
            ys.append(v)
        taste[lab] = {"n": len(xs), "spearman_mean_rank": spearman(xs, ys),
                      "spearman_best_rank": spearman(xb, ys)}
    print_table(["label", "n", "spearman(draft_rank, label)", "spearman(best rank, label)"],
                [[lab, t["n"], fmt(t["spearman_mean_rank"]), fmt(t["spearman_best_rank"])]
                 for lab, t in taste.items()])
    print("\ndraft_rank is normalized position in a set's human pick order, so "
          "LOWER is better;\na negative spearman therefore means human taste "
          "and the empirical labels agree.")
    return taste


def _cells(rows: list[tuple]) -> dict[tuple, list[float]]:
    cells: dict = defaultdict(list)
    for _, c, v in rows:
        cells[c].append(v)
    return cells


def _mean(rows: list[tuple]) -> float:
    return float(np.mean([v for _, _, v in rows])) if rows else float("nan")


def matched_control(rem: list[tuple], oth: list[tuple]) -> tuple[float, list[dict]]:
    """Direct standardization: the control mean reweighted to the removed
    cards' (MV bucket x is_creature) composition, and the matched cells."""
    cells_o, cells_r = _cells(oth), _cells(rem)
    num = den = 0.0
    matched_cells = []
    for c, vs in sorted(cells_r.items()):
        if c not in cells_o:
            continue
        w_ = len(vs)
        num += w_ * float(np.mean(cells_o[c]))
        den += w_
        matched_cells.append({"mv_bucket": c[0], "is_creature": c[1],
                              "n_removed": len(vs),
                              "mean_removed": float(np.mean(vs)),
                              "n_control": len(cells_o[c]),
                              "mean_control": float(np.mean(cells_o[c]))})
    return (num / den if den else float("nan")), matched_cells


def blacklist_entry(lab: str, rows: list[tuple]) -> dict:
    """The removed cards' mean label against the raw and matched controls."""
    rem = [r for r in rows if r[0]]
    oth = [r for r in rows if not r[0]]
    m_rem, m_oth = _mean(rem), _mean(oth)
    m_match, matched_cells = matched_control(rem, oth)
    print(f"{lab}: removed n={len(rem)} mean={m_rem:+.4f} | "
          f"control n={len(oth)} raw mean={m_oth:+.4f} "
          f"matched mean={m_match:+.4f} | "
          f"diff raw {m_rem - m_oth:+.4f}, matched {m_rem - m_match:+.4f}")
    return {"n_removed": len(rem), "n_control": len(oth),
            "mean_removed": m_rem, "mean_control_raw": m_oth,
            "mean_control_matched": m_match,
            "diff_raw": m_rem - m_oth,
            "diff_matched": m_rem - m_match,
            "cells": matched_cells}


def _blacklist_rows(hints: dict[str, dict], wr: dict[str, dict], lab: str) -> list[tuple]:
    """``(removed, (MV bucket, is_creature), label)`` per hinted card with an MV."""
    return [(int(h["ai_remove_deck"]),
             (min(int(float(h["mv"])), MAX_MV_BUCKET), int(h["is_creature"])), v)
            for h, v in labelled(hints, wr, lab, "mv")]


def _print_blacklist_cells(black: dict) -> None:
    if CELL_LABEL in black:
        print()
        print_table(["MV bucket", "creature", "n removed", "mean removed", "n control",
                     "mean control"],
                    [[c["mv_bucket"], c["is_creature"], c["n_removed"],
                      f"{c['mean_removed']:+.4f}", c["n_control"],
                      f"{c['mean_control']:+.4f}"] for c in black[CELL_LABEL]["cells"]])
    print("\nA negative matched diff on shrunk_played_rate is the direct "
          "footprint of Forge's\nhand-written blacklist in the corpus: "
          "those cards were rarely put in decks, so the\nlabels -- and any "
          "model trained on them -- inherit the blacklist.")


def blacklist(hints: dict[str, dict], wr: dict[str, dict]) -> dict[str, dict]:
    print("\n### Blacklist inheritance: AI:RemoveDeck cards vs matched "
          "controls\n")
    black = {}
    for lab in BLACKLIST_LABELS:
        rows = _blacklist_rows(hints, wr, lab)
        if rows:
            black[lab] = blacklist_entry(lab, rows)
    if black:
        _print_blacklist_cells(black)
    return black


def probe_d_joins(wr: dict[str, dict], hints_csv: Path) -> dict:
    banner("D2 -- FORGE ANNOTATIONS vs WIN-RATE LABELS")
    hints = load_hints(hints_csv)
    if not hints:
        print(f"missing {hints_csv} -- run forge_hints.py first")
        return {}
    overlap = len(set(hints) & set(wr))
    print(f"forge_hints rows {len(hints)}; winnability-label rows {len(wr)}; "
          f"name overlap {overlap}")
    out: dict = {"n_hints": len(hints), "n_winnability_labels": len(wr), "n_overlap": overlap}
    out["draft_rank_vs_labels"] = draft_taste(hints, wr)
    out["ai_remove_deck"] = blacklist(hints, wr)
    return out
