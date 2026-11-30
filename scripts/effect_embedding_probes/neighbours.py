"""Nearest neighbours of well-known abilities, and what k-means clusters hold.

Two readings of the shipping embedding that need no feature table:

1. **Neighbours.** For each ability line of a handful of well-known cards
   (Lightning Bolt, Llanowar Elves, Giant Growth, Wrath of God, Divination,
   Pacifism, Counterspell, Glorious Anthem, Serra Angel, Murder), the eight
   nearest other unique texts by cosine similarity of the **centred** vectors.
   Centred because the mean vector is large (about 40% of the average norm),
   so raw cosine mostly measures closeness to the mean.
2. **Clusters.** k-means with k = 40 on the full space, the residual space
   (API-type means removed) and the taxonomy baseline. For each full-space
   cluster, its size, its three most common API types with their shares, and
   the prose of the three texts nearest its centre. For each space, the
   normalized mutual information (NMI, 0 = independent, 1 = identical
   partitions) between the clusters and the API type, line kind and target
   type.

Run: ``python scripts/effect_embedding_probes/neighbours.py`` (CPU, ~1 min).
Writes ``neighbours.md`` and ``clusters.md``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.markdown import md_table

from effect_embedding_probes.common import (  # noqa: E402
    SEED,
    ProbePaths,
    add_probe_arguments,
    group_means_residual,
    has_taxonomy,
    load_texts,
    matrix,
    resolve_paths,
    to_markdown,
    write_markdown,
)
from effects.infrastructure.sidecar_io import encoded_lines, read_sidecar  # noqa: E402

CARDS = ("lightning bolt", "llanowar elves", "giant growth", "wrath of god",
         "divination", "pacifism", "counterspell", "glorious anthem",
         "serra angel", "murder")
K = 40


def card_texts(card: str, paths: ProbePaths) -> list[str]:
    """One card's texts on the checkpoint's surface, read from its own sidecar."""
    stem = card.replace(" ", "_").replace("'", "")
    root = paths.tree_root("cardsfolder")
    if root is None:
        return []
    path = root / stem[0] / f"{stem}.provenance.json"
    if not path.exists():
        return []
    return [encoded.text for encoded in encoded_lines(path, read_sidecar(path), paths.surface)]


def centred_unit(E: np.ndarray) -> np.ndarray:
    centred = E - E.mean(axis=0)
    return centred / np.linalg.norm(centred, axis=1, keepdims=True)


def neighbours_report(table: pd.DataFrame, full: np.ndarray, paths) -> str:
    """``neighbours.md``: each well-known card's encoded lines with their eight
    nearest texts by centred cosine."""
    U = centred_unit(full)
    index = {text: i for i, text in enumerate(table.text)}
    lines = ["# Nearest neighbours of well-known abilities (centred cosine)", ""]
    for card in CARDS:
        rows = [index[t] for t in card_texts(card, paths) if t in index]
        lines += card_section(table, U, card, rows)
    return "\n".join(lines)


def card_section(table: pd.DataFrame, U: np.ndarray, card: str, rows: list[int]) -> list[str]:
    if not rows:
        return [f"*{card}: no encoded line*\n"]
    return [line for i in rows for line in neighbour_lines(table, U, card, i)]


def neighbour_lines(table: pd.DataFrame, U: np.ndarray, card: str, i: int) -> list[str]:
    """One encoded line of ``card``: its heading and its nearest texts."""
    sims = U @ U[i]
    sims[i] = -np.inf
    return [
        f"## {card} — `{table.text.iloc[i][:120]}`",
        f"API {table.api.iloc[i]}, prose: {table.prose.iloc[i][:100]}\n",
        md_table(["cosine", "card", "API", "prose"],
                 [[f"{sims[j]:.3f}", table.card.iloc[j], table.api.iloc[j],
                   _shown(table, j, 100)]
                  for j in np.argsort(sims)[::-1][:8]], "rlll"),
        "",
    ]


def _shown(table: pd.DataFrame, i: int, width: int) -> str:
    """Row ``i``'s prose, or its script text where it has none, cut to ``width``."""
    return (table.prose.iloc[i] or table.text.iloc[i])[:width]


def embedding_spaces(table: pd.DataFrame, full: np.ndarray) -> dict[str, np.ndarray]:
    """The spaces clustered: the full ``e``, its API-type residual, and the taxonomy
    baseline's ``e`` only where that baseline's cache exists (FR-072)."""
    spaces = {"full": full, "residual": group_means_residual(full, table["api"])}
    if has_taxonomy(table):
        spaces["taxonomy"] = matrix(table, "e_tax")
    return spaces


def nmi_row(table: pd.DataFrame, space: str, labels: np.ndarray) -> dict:
    """Normalized mutual information of one space's clusters with each category."""
    return {
        "space": space,
        "NMI with API type": normalized_mutual_info_score(table.api, labels),
        "NMI with line kind": normalized_mutual_info_score(table.line_kind, labels),
        "NMI with target type": normalized_mutual_info_score(table.target, labels),
    }


def clusters_report(table: pd.DataFrame, full: np.ndarray, nmi: pd.DataFrame,
                    fit: KMeans) -> str:
    """``clusters.md``: the agreement table, then each full-space cluster, largest first."""
    order = pd.Series(fit.labels_).value_counts().index
    rows = [cluster_row(table, full, fit, c) for c in order]
    out = ["# k-means clusters (k = 40)", "", "## Agreement with script categories",
           "", "Normalized mutual information between the cluster labels and "
           "each category.", "", to_markdown(nmi), "", "## Full-space clusters", "",
           md_table(["cluster", "texts", "top API types (share)",
                     "texts nearest the centre"], rows, "rrll")]
    return "\n".join(out) + "\n"


def cluster_row(table: pd.DataFrame, full: np.ndarray, fit: KMeans, c: int) -> list:
    """One cluster: its size, its three commonest API types and the three texts
    nearest its centre."""
    members = np.flatnonzero(fit.labels_ == c)
    apis = table.api.iloc[members].value_counts(normalize=True).head(3)
    dist = np.linalg.norm(full[members] - fit.cluster_centers_[c], axis=1)
    examples = " // ".join(_shown(table, i, 70) for i in members[np.argsort(dist)[:3]])
    return [c, len(members), ", ".join(f"{a} {s:.0%}" for a, s in apis.items()), examples]


def main() -> None:
    parser = add_probe_arguments(
        argparse.ArgumentParser(description=__doc__.splitlines()[0]),
    )
    paths = resolve_paths(parser.parse_args())
    table = load_texts(paths)
    full = matrix(table, "e_full")
    (paths.out / "neighbours.md").write_text(neighbours_report(table, full, paths),
                                              encoding="utf-8")
    fits = {name: KMeans(n_clusters=K, n_init=4, random_state=SEED).fit(E)
            for name, E in embedding_spaces(table, full).items()}
    nmi = pd.DataFrame([nmi_row(table, name, fit.labels_) for name, fit in fits.items()])
    (paths.out / "clusters.md").write_text(clusters_report(table, full, nmi, fits["full"]),
                                            encoding="utf-8")
    write_markdown(nmi, paths.out / "clusters_nmi.md", "Cluster / category agreement")
    print(nmi.to_string(index=False))


if __name__ == "__main__":
    from effect_embedding_probes.common import main_with_manifest

    main_with_manifest(main, __file__)
