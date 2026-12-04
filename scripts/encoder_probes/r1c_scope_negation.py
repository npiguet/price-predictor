"""R1c — scope and negation flips against a matched placebo null.

Four minimal edits, each of which should push ``play_score`` *down* if the
encoder reads scope rather than tokens:

a. **lockdown aura** — ``enchanted creature can't attack or block`` →
   ``CARDNAME can't attack or block`` (the restriction now binds the aura
   itself, which cannot attack anyway: the card becomes blank).
b. **removal** — ``destroy target [adj] creature.`` → ``... you control.``
c. **pump** — ``gets +N/+N until end of turn`` → ``gets -N/-N ...``.
d. **targeting** — ``target opponent`` → ``you``.

Each family carries two nulls measured on *its own base cards*: the
placebo-edit family from ``probe_lib`` where the card supports one, and a
universal line-order permutation (the converted format is a field list,
so line order is a formatting convention, not meaning).

Outputs ``r1c_*.csv`` + ``r1c_summary.json`` in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci  # noqa: E402

GATE = pl.MANIFOLD_GATE
SD_PLAY_SCORE = pl.SD["play_score"]
SEED = 909
MAX_PER_FAMILY = 400
# The fewest cards an edit's shift is computed over, and the fewest a
# flip-vs-null comparison or the on-manifold flip is.
MIN_EDITED = 3
MIN_PAIRED = 5

LOCKDOWN = re.compile(r"enchanted creature can't attack or block", re.I)
REMOVAL = re.compile(r"(destroy target (?:[a-z]+ )?creature)\.", re.I)
PUMP = re.compile(r"\+(\d+)/\+(\d+) until end of turn", re.I)
OPPONENT = re.compile(r"target opponent", re.I)


def edit_lockdown(t: str) -> str | None:
    return LOCKDOWN.sub("CARDNAME can't attack or block", t) if LOCKDOWN.search(t) else None


def edit_removal(t: str) -> str | None:
    if not REMOVAL.search(t) or "you control" in t.lower():
        return None
    return REMOVAL.sub(lambda m: m.group(1) + " you control.", t)


def edit_pump(t: str) -> str | None:
    if not PUMP.search(t):
        return None
    return PUMP.sub(lambda m: f"-{m.group(1)}/-{m.group(2)} until end of turn", t)


def edit_opponent(t: str) -> str | None:
    return OPPONENT.sub("you", t) if OPPONENT.search(t) else None


FAMILIES = {
    "a_lockdown_aura": edit_lockdown,
    "b_removal_you_control": edit_removal,
    "c_pump_to_shrink": edit_pump,
    "d_opponent_to_you": edit_opponent,
}


def line_shuffle(t: str, rng: np.random.Generator) -> str:
    lines = t.splitlines()
    if len(lines) < 2:
        return t
    for _ in range(8):
        order = rng.permutation(len(lines))
        if list(order) != list(range(len(lines))):
            break
    return "\n".join(lines[i] for i in order)


def family_hits(texts: dict[int, str], edit, rng: np.random.Generator) -> list[int]:
    """The rows whose text ``edit`` applies to, at most ``MAX_PER_FAMILY`` of them."""
    hits = [i for i, t in texts.items() if edit(t) is not None]
    if len(hits) > MAX_PER_FAMILY:
        hits = sorted(rng.choice(hits, MAX_PER_FAMILY, replace=False))
    return hits


def family_variants(family: str, texts: dict[int, str], rng: np.random.Generator,
                    freq: Counter) -> list[pl.Variant]:
    """The family's hits (:func:`family_hits`), each with its base, flipped and
    line-shuffled text and its placebo edits."""
    edit = FAMILIES[family]
    hits = family_hits(texts, edit, rng)
    print(f"{family}: {len(hits)} cards", flush=True)
    specs: list[pl.Variant] = []
    for i in hits:
        base = texts[i]
        base_variant = pl.Variant(family, i, "base", base)
        specs.append(base_variant)
        specs.append(pl.Variant(family, i, "flip", edit(base)))
        specs.append(pl.Variant(family, i, "null_line_order", line_shuffle(base, rng)))
        specs += pl.placebo_variants(base_variant, freq, prefix="null_")
    return specs


def by_row(sub: pd.DataFrame, variant: str) -> pd.DataFrame:
    return sub[sub["variant"] == variant].set_index("row")


def variant_entry(d: np.ndarray, variant: str, n_off_manifold: int) -> dict:
    """One edit's shift of ``play_score`` from the base text, in label-SD units."""
    # str hash() is salted per process; crc32 keeps the CI reproducible
    lo, hi = bootstrap_ci(d, Resample(seed=zlib.crc32(variant.encode()) % 1000))
    return {
        "n": int(len(d)),
        "mean_delta": float(d.mean()),
        "mean_delta_sd_units": float(d.mean() / SD_PLAY_SCORE),
        "ci95_sd_units": [lo / SD_PLAY_SCORE, hi / SD_PLAY_SCORE],
        "median_abs_delta_sd_units": float(np.median(np.abs(d)) / SD_PLAY_SCORE),
        "frac_negative": float((d < 0).mean()),
        "n_off_manifold": n_off_manifold,
    }


def add_variant_entries(rec: dict, sub: pd.DataFrame, base: pd.DataFrame) -> None:
    """``rec["flip"]`` and ``rec["nulls"][variant]``: every edit with at least
    ``MIN_EDITED`` cards against its base text."""
    for variant in sorted(sub["variant"].unique()):
        if variant == "base":
            continue
        v = by_row(sub, variant)
        common = base.index.intersection(v.index)
        d = (v.loc[common, "play_score"] - base.loc[common, "play_score"]).to_numpy()
        if len(d) < MIN_EDITED:
            continue
        entry = variant_entry(d, variant, int((v.loc[common, "manifold_dist"] > GATE).sum()))
        if variant != "flip":
            rec.setdefault("nulls", {})[variant] = entry
        else:
            rec["flip"] = entry


def flip_vs_null(d_flip: pd.Series, d_null: pd.Series) -> dict:
    """|flip shift| against |null shift| on the cards both apply to."""
    common = d_null.index
    _, p = mannwhitneyu(d_flip.loc[common], d_null, alternative="greater")
    return {
        "n_paired": int(len(common)),
        "median_abs_flip_sd": float(d_flip.loc[common].median() / SD_PLAY_SCORE),
        "median_abs_null_sd": float(d_null.median() / SD_PLAY_SCORE),
        "frac_flip_exceeds_null": float((d_flip.loc[common].to_numpy()
                                         > d_null.to_numpy()).mean()),
        "mannwhitney_p": float(p),
    }


def flip_vs_nulls(sub: pd.DataFrame, base: pd.DataFrame, flip: pd.DataFrame) -> dict:
    """:func:`flip_vs_null` per null edit sharing at least ``MIN_PAIRED`` cards with the flip."""
    d_flip = (flip["play_score"] - base.loc[flip.index, "play_score"]).abs()
    out = {}
    for variant in sub["variant"].unique():
        if not variant.startswith("null_"):
            continue
        v = by_row(sub, variant)
        common = v.index.intersection(flip.index)
        if len(common) < MIN_PAIRED:
            continue
        d_null = (v.loc[common, "play_score"] - base.loc[common, "play_score"]).abs()
        out[variant] = flip_vs_null(d_flip, d_null)
    return out


def flip_on_manifold_only(base: pd.DataFrame, flip: pd.DataFrame) -> dict | None:
    """The flip recomputed on its on-manifold cards, None below ``MIN_PAIRED`` of them."""
    keep = flip["manifold_dist"] <= GATE
    if keep.sum() < MIN_PAIRED:
        return None
    d = (flip.loc[keep, "play_score"] - base.loc[flip.index[keep], "play_score"]).to_numpy()
    return {
        "n": int(keep.sum()),
        "mean_delta_sd_units": float(d.mean() / SD_PLAY_SCORE),
        "frac_negative": float((d < 0).mean()),
    }


def family_record(frame: pd.DataFrame, family: str) -> dict:
    sub = frame[frame["family"] == family]
    base = by_row(sub, "base")
    rec: dict = {"n": int(len(base))}
    add_variant_entries(rec, sub, base)
    flip = by_row(sub, "flip")
    rec["vs_nulls"] = flip_vs_nulls(sub, base, flip)
    on_manifold = flip_on_manifold_only(base, flip)
    if on_manifold is not None:
        rec["flip_on_manifold_only"] = on_manifold
    return rec


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths, features=False, text=True)
    texts = {i: "\n".join(cc.lines(t)) for i, t in enumerate(join["text"])}

    rng = np.random.default_rng(SEED)
    freq = pl.subtype_frequencies(paths.cards_path, paths.subtype_cache)

    specs: list[pl.Variant] = []
    for family in FAMILIES:
        specs += family_variants(family, texts, rng, freq)

    frame = pl.score_variants(paths, specs, join)
    frame.to_csv(paths.out_dir / "r1c_variants.csv", index=False)

    out: dict = {"label_sd_play_score": SD_PLAY_SCORE, "gate": GATE,
                 "families": {family: family_record(frame, family) for family in FAMILIES}}
    pl.write_summary(out, paths.out_dir / "r1c_summary.json")


if __name__ == "__main__":
    sys.exit(main())
