"""A one-dimensional additive scale from pairwise swap differences.

C1 swaps each base card's keyword for every other keyword, C5 its type line
for every other type line. Both reduce the ordered pairwise matrix to one
value per label by weighted least squares on ``delta(K->K') = v(K') - v(K)``,
with a cluster bootstrap over the base cards that carry each label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def fit_scale(pairs: pd.DataFrame, labels: list[str], col: str) -> dict:
    """Weighted least squares for v with delta(K->K') = v(K') - v(K).

    Rows are weighted by sqrt(n carriers); a heavy sum-to-zero row pins the
    otherwise free additive constant.
    """
    idx = {k: i for i, k in enumerate(labels)}
    A = np.zeros((len(pairs), len(labels)))
    for r, (f, t) in enumerate(zip(pairs["from"], pairs["to"])):
        A[r, idx[t]] += 1.0
        A[r, idx[f]] -= 1.0
    w = np.sqrt(pairs["n"].to_numpy(float))
    A2 = np.vstack([A * w[:, None], np.full((1, len(labels)), 1e3)])
    y2 = np.concatenate([pairs[col].to_numpy(float) * w, [0.0]])
    v, *_ = np.linalg.lstsq(A2, y2, rcond=None)
    return {k: float(v[idx[k]]) for k in labels}


@dataclass(frozen=True)
class CarrierGroups:
    """The label set of a pairwise scale and, per label, the base-card rows
    that carry it (an empty group is a label nothing carries)."""

    groups: list[np.ndarray]
    labels: list[str]


def scale_from_matrix(W: np.ndarray, carriers: CarrierGroups) -> np.ndarray:
    """:func:`fit_scale` straight from the (n_base x n_label) prediction matrix,
    each label's carriers being the rows in its group."""
    labels = carriers.labels
    rows = []
    for gi, sel in enumerate(carriers.groups):
        if len(sel) == 0:
            continue
        means = W[sel].mean(axis=0)
        rows += [{"from": labels[gi], "to": labels[gj], "n": len(sel),
                  "delta": means[gj] - means[gi]}
                 for gj in range(len(labels)) if gj != gi]
    scale = fit_scale(pd.DataFrame(rows), labels, "delta")
    return np.array([scale[k] for k in labels])


def bootstrap_scales(Ws: list[np.ndarray], carriers: CarrierGroups,
                     n_boot: int, seed: int) -> list[np.ndarray]:
    """Per matrix in ``Ws``, (n_boot x n_label) scales refitted on carriers
    resampled within each group; every matrix sees the same resamples."""
    rng = np.random.default_rng(seed)
    boots = [np.empty((n_boot, len(carriers.labels))) for _ in Ws]
    for b in range(n_boot):
        res = [rng.choice(g, len(g), replace=True) if len(g) else g
               for g in carriers.groups]
        resampled = CarrierGroups(res, carriers.labels)
        for W, boot in zip(Ws, boots):
            boot[b] = scale_from_matrix(W, resampled)
    return boots
