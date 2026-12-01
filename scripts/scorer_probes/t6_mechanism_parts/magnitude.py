"""T6 P3, magnitude stripping at the pooling boundary: the SAB stack's output
(PMA's input) scaled by alpha and rescored."""

from __future__ import annotations

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from scorer_probes.t6_mechanism_parts.common import Ctx, DeckSample, fidelity

ALPHAS = [0.25, 0.5, 1.0, 2.0, 4.0]


def scaled_scores(ctx: Ctx, mats: list[np.ndarray], alpha: float) -> np.ndarray:
    """Scores with the last SAB layer's output multiplied by ``alpha``."""
    def hook(_m, _a, output):
        return output * alpha

    handle = ctx.model.sab_layers[-1].register_forward_hook(hook)
    try:
        return ctx.score(mats)
    finally:
        handle.remove()


def probe3(ctx: Ctx, sample: DeckSample, n_decks: int) -> dict:
    banner("## P3 -- magnitude stripping at the pooling boundary")
    which, ref = sample.head(n_decks)
    mats = ctx.mats(which)
    print(f"scaling the SAB-stack output (input to PMA) on {len(which)} decks")

    rows = [{"alpha": alpha, **fidelity(scaled_scores(ctx, mats, alpha), ref)}
            for alpha in ALPHAS]

    print()
    print_table(["alpha", "pearson vs full", "spearman vs full", "mean abs dScore",
                 "max abs dScore", "score mean", "score std"],
                [[row["alpha"], fmt(row["pearson_vs_full"]), fmt(row["spearman_vs_full"]),
                  fmt(row["mean_abs_dscore"]), fmt(row["max_abs_dscore"]),
                  fmt(row["score_mean"], 3), fmt(row["score_std"], 3)] for row in rows])
    print(f"\n(unscaled score std on these decks = {fmt(ref.std(), 4)})")
    print("Scaling x also scales PMA's attention logits (q.k grows with |k|), so "
          "invariance here is a strong claim: neither the value magnitudes nor "
          "the attention sharpness reach the MLP -- PMA's LayerNorm removes both.")
    return {"n_decks": len(which), "alphas": ALPHAS, "rows": rows,
            "ref_score_std": float(ref.std())}
