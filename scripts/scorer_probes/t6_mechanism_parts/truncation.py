"""T6 P1, PC-truncation of the text block: every card's text dims projected
onto the top-k principal components of the text corpus and rescored, as score
fidelity against the full model and as validation match accuracy."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import coin_flip_band, pairwise_correct
from scorer_probes import probe_lib as pl
from scorer_probes.t6_mechanism_parts.common import Ctx, DeckSample, fidelity


@dataclass(frozen=True)
class PcaBasis:
    """The text corpus's PCA (``text_pca_512.npz``): its mean, its orthonormal
    components (rows) and the cumulative explained-variance share."""

    mean: np.ndarray
    components: np.ndarray
    cumulative: np.ndarray

    @classmethod
    def load(cls, path: Path) -> PcaBasis:
        pca = np.load(path)
        return cls(pca["mean"].astype(np.float32), pca["components"].astype(np.float32),
                   np.cumsum(pca["explained"].astype(np.float64)))

    def explained(self, k: int) -> float:
        """The variance share of the top ``k`` components."""
        return float(self.cumulative[k - 1]) if k > 0 else 0.0

    def orthonormality_error(self):
        comps = self.components
        return np.abs(comps @ comps.T - np.eye(comps.shape[0])).max()

    def truncate(self, emb: np.ndarray, k: int, pooled_vector_dim: int) -> np.ndarray:
        """Copy of ``emb`` with text dims projected onto the top-k PCs.

        k=0 -> every card's text block becomes the corpus PCA mean.
        k=512 -> exact reconstruction (the components are a full orthonormal basis).
        The trailing deterministic block is left untouched.
        """
        out = emb.copy()
        if k >= self.components.shape[0]:
            return out
        text = emb[:, :pooled_vector_dim]
        if k == 0:
            out[:, :pooled_vector_dim] = self.mean
        else:
            V = self.components[:k]
            out[:, :pooled_vector_dim] = self.mean + (text - self.mean) @ V.T @ V
        return out


@dataclass(frozen=True)
class Truncation:
    """One rescoring per k: the deck sample against the full model, and the
    validation matches' decks for accuracy."""

    ctx: Ctx
    sample: DeckSample
    validation_matches: pl.MatchIndex
    basis: PcaBasis

    def row(self, k: int) -> dict:
        t0 = time.time()

        def trunc(mat):
            return self.basis.truncate(mat, k, self.ctx.pooled_vector_dim)

        s = self.ctx.score(self.ctx.mats(self.sample.decks, trunc))
        row = {"k": k, "explained_var": self.basis.explained(k),
               **fidelity(s, self.sample.scores)}
        if self.validation_matches.decks:
            matches = self.validation_matches
            diff = matches.margin(self.ctx.score(self.ctx.mats(matches.decks, trunc)))
            row["match_acc"] = float(pairwise_correct(diff).mean())
            row["match_tie_rate"] = float((diff == 0).mean())
        row["seconds"] = round(time.time() - t0, 1)
        print(f"  k={k:<4d} rho={fmt(row['spearman_vs_full'])} r={fmt(row['pearson_vs_full'])} "
              f"|dS|={fmt(row['mean_abs_dscore'], 3)} "
              f"acc={fmt(row.get('match_acc'), 4)} ({row['seconds']}s)")
        return row


def smallest_k(rows: list[dict], thresh: float) -> int | None:
    """The smallest k whose rank correlation with the full model reaches ``thresh``."""
    return next((row["k"] for row in sorted(rows, key=lambda r: r["k"])
                 if row["spearman_vs_full"] >= thresh), None)


def print_fidelity(rows: list[dict], full_scores: np.ndarray, k95, k99) -> None:
    print("\n### P1a -- score fidelity vs full model\n")
    print_table(["k", "cum. explained var", "pearson r", "spearman rho", "mean abs dScore",
                 "max abs dScore"],
                [[row["k"], fmt(row["explained_var"]), fmt(row["pearson_vs_full"]),
                  fmt(row["spearman_vs_full"]), fmt(row["mean_abs_dscore"]),
                  fmt(row["max_abs_dscore"])] for row in rows])
    print(f"\n(full-model score std over the sample = {fmt(full_scores.std(), 4)})")
    print(f"smallest k with spearman >= 0.95 : {k95}")
    print(f"smallest k with spearman >= 0.99 : {k99}")


def print_validation(rows: list[dict], full_acc: float, n: int) -> None:
    print("\n### P1b -- validation match prediction (score(winner) > score(loser))\n")
    print_table(["k", "accuracy", "tie rate", "delta vs full"], [
        [row["k"], fmt(row["match_acc"]), f"{100 * row['match_tie_rate']:.1f}%",
         fmt(row["match_acc"] - full_acc)]
        for row in rows])
    band = coin_flip_band(n)
    print(f"\n(noise band +/-{band:.4f} = 2 SE at n={n} matches)")
    keep = [row["k"] for row in rows if abs(row["match_acc"] - full_acc) <= band]
    if keep:
        print(f"smallest k whose validation accuracy is within noise of the full "
              f"model: k={min(keep)}")


def probe1(ctx: Ctx, sample: DeckSample, validation_matches: pl.MatchIndex, ks: list[int]) -> dict:
    banner("## P1 -- PC-truncation of the text block")
    basis = PcaBasis.load(ctx.text_pca)
    print(f"PCA: {ctx.text_pca.name}  components={basis.components.shape}  "
          f"orthonormality err={basis.orthonormality_error():.2e}")
    print(f"score fidelity on {len(sample.decks)} real decks; "
          f"validation task on {len(validation_matches)} matches / "
          f"{len(validation_matches.decks)} distinct decks")

    truncation = Truncation(ctx, sample, validation_matches, basis)
    rows = [truncation.row(k) for k in ks]
    k95, k99 = smallest_k(rows, 0.95), smallest_k(rows, 0.99)
    full_acc = max(rows, key=lambda r: r["k"]).get("match_acc")
    print_fidelity(rows, sample.scores, k95, k99)
    if validation_matches.decks:
        print_validation(rows, full_acc, len(validation_matches))

    print("\n**Reading**: k is the number of text directions the scorer is allowed "
          "to see. k=0 erases per-card text entirely (deterministic block only); "
          "the k where rho saturates is the effective text rank the scorer reads.")
    return {"ks": ks, "rows": rows, "smallest_k_rho95": k95, "smallest_k_rho99": k99,
            "full_match_acc": full_acc, "n_matches": len(validation_matches),
            "n_match_decks": len(validation_matches.decks),
            "explained_var_cumulative": {str(k): basis.explained(k) for k in ks}}
