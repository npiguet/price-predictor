"""Which API types the embedding merges, and whether it reads amounts within one.

Two follow-ups to ``linear_probes.py`` on the shipping embedding:

1. **Merged API types.** A multinomial logistic probe from ``e`` to the API
   type (types under 20 texts pooled), out of fold, grouped by carrying card.
   Reports the API-type pairs the probe confuses most often, as the share of
   the first type's texts it assigns to the second — two types the embedding
   places together read as one effect. Also reports the same accuracy from a
   20-nearest-neighbour classifier, which is not limited to linear
   boundaries.
2. **Amounts within an API type.** For each numeric amount (damage, counters,
   power, toughness, cards, life, tokens, activation mana), the out-of-fold
   R² of a ridge probe after subtracting each API type's mean from both the
   embedding and the amount, so only variation *within* a type is scored.
   Every text is used; a text without the amount has 0, and a variable
   amount (``X``) is left out, and each amount is clipped at its 0.1st/99.9th
   percentiles. Run on the full and taxonomy spaces.

Run: ``python scripts/effect_embedding_probes/type_merging.py`` (CPU, ~3 min).
Writes ``api_confusion.md`` and ``amounts_within_type.md``.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.stats import CrossFit, oof_predict, weighted_r2

from effect_embedding_probes.common import (  # noqa: E402
    MarkdownStyle,
    add_probe_arguments,
    group_means_residual,
    has_taxonomy,
    matrix,
    prepared,
    resolve_paths,
    winsorized,
    write_markdown,
)

AMOUNTS = ("amt_damage", "amt_counters", "amt_power", "amt_toughness",
           "amt_cards", "amt_life", "amt_tokens", "cost_mana")


def within_r2(X, y, api, groups) -> float:
    ok = np.isfinite(y)
    frame = pd.DataFrame({"y": y[ok], "api": api[ok]})
    yr = (frame.y - frame.groupby("api").y.transform("mean")).to_numpy()
    Xr = group_means_residual(X[ok], pd.Series(api[ok]))
    return weighted_r2(yr, oof_predict(Ridge(alpha=10.0), Xr, yr, CrossFit(groups[ok])))


def confusion_note(y: np.ndarray, linear: np.ndarray, knn: np.ndarray, counts: pd.Series) -> str:
    return (f"Out-of-fold over {len(y)} texts, GroupKFold(5) by carrying card. "
            f"Accuracy: linear {np.mean(linear == y):.3f}, 20-nearest-neighbour "
            f"{np.mean(knn == y):.3f}, majority class "
            f"{counts.iloc[0] / len(y):.3f}.")


def confused_pairs(y: np.ndarray, linear: np.ndarray, counts: pd.Series) -> pd.DataFrame:
    """The 30 API-type pairs the linear probe confuses most, as a share of the first type."""
    confusion = pd.crosstab(pd.Series(y, name="true"), pd.Series(linear, name="pred"))
    pairs = [{"API type": true, "texts": int(counts[true]), "probe says": pred,
              "share": confusion.loc[true, pred] / counts[true]}
             for true in confusion.index for pred in confusion.columns
             if true != pred and counts[true] >= 100]
    return pd.DataFrame(pairs).sort_values("share", ascending=False).head(30)


def type_recall(y: np.ndarray, linear: np.ndarray, knn: np.ndarray,
                counts: pd.Series) -> pd.DataFrame:
    """Per-type recall of both probes, for the 40 largest types."""
    return pd.DataFrame({
        "API type": counts.index,
        "texts": counts.to_numpy(),
        "linear recall": [float((linear[y == t] == t).mean()) for t in counts.index],
        "20-NN recall": [float((knn[y == t] == t).mean()) for t in counts.index],
    }).head(40)


def write_api_confusion(paths, table: pd.DataFrame, groups: np.ndarray) -> None:
    """Which API types the embedding merges: the confusion pairs and per-type recall."""
    X = StandardScaler().fit_transform(matrix(table, "e_full"))
    y = table["api_c"].to_numpy(object)
    linear = oof_predict(LogisticRegression(max_iter=500), X, y, CrossFit(groups))
    knn = oof_predict(KNeighborsClassifier(n_neighbors=20), X, y, CrossFit(groups))
    counts = pd.Series(y).value_counts()
    pairs = confused_pairs(y, linear, counts)
    style = MarkdownStyle(note=confusion_note(y, linear, knn, counts))
    write_markdown(pairs, paths.out / "api_confusion.md",
                   "API-type pairs the linear probe confuses most", style)
    write_markdown(type_recall(y, linear, knn, counts), paths.out / "api_recall.md",
                   "Per-type recall of the API-type probes (40 largest types)", style)
    print(style.note)
    print(pairs.head(15).to_string(index=False))


def write_amounts(paths, table: pd.DataFrame, groups: np.ndarray) -> None:
    """Whether the embedding reads each amount within an API type."""
    rows = []
    api = table["api"].to_numpy(object)
    # The taxonomy columns only where that baseline's cache exists (FR-072).
    sources = [("full", "e_full")]
    if has_taxonomy(table):
        sources.append(("taxonomy", "e_tax"))
    for column in AMOUNTS:
        values = winsorized(table[column].to_numpy(float))
        row = {"amount": column,
               "texts with a nonzero value": int((np.nan_to_num(values) != 0).sum())}
        for space, source in sources:
            row[f"{space}, within type"] = within_r2(
                matrix(table, source), values, api, groups)
        rows.append(row)
    frame = pd.DataFrame(rows)
    write_markdown(frame, paths.out / "amounts_within_type.md",
                   "Amounts read within an API type (out-of-fold R²)",
                   MarkdownStyle(note="Both the embedding and the amount have their "
                                      "API-type mean subtracted; ridge alpha 10, "
                                      "GroupKFold(5) by carrying card."))
    print(frame.to_string(index=False))


def main() -> None:
    parser = add_probe_arguments(
        argparse.ArgumentParser(description=__doc__.splitlines()[0]),
    )
    paths = resolve_paths(parser.parse_args())
    warnings.simplefilter("ignore", ConvergenceWarning)
    table, _ = prepared(paths)
    groups = table["group"].to_numpy()
    write_api_confusion(paths, table, groups)
    write_amounts(paths, table, groups)


if __name__ == "__main__":
    from effect_embedding_probes.common import main_with_manifest

    main_with_manifest(main, __file__)
