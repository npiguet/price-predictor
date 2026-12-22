"""Ridge-probe harness for linear decodability of a card embedding.

Fits one weighted ridge regression per winnability label from an embedding
matrix, cross-validating the penalty over a fixed grid. It answers "how much of
each label is linearly readable from this vector", which is what makes two
encoders comparable on the same feature table.

This is the harness
[`experiments/2026-08-28-encoder-preferences.md`](../../../experiments/2026-08-28-encoder-preferences.md)
was run with, moved out of `scripts/encoder_probes/probe_lib.py` so it can be
imported: `scripts/` is not a package, and importing that module runs
side effects and resolves a NAS path at module scope. Every path here is a
parameter and nothing runs at import time.

`fit_probes` takes an arbitrary embedding matrix and a label table row-aligned
with it, so the caller decides which encoder and which cards are in scope.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Label order matches ``sealed.application.winnability_labels``' ``LABEL_NAMES`` and the
# column order of ``winnability-labels.txt``.
LABELS: tuple[str, ...] = (
    "play_score", "draw_score", "played_rate", "cast_lift",
    "color_lift_W", "color_lift_U", "color_lift_B", "color_lift_R",
    "color_lift_G",
)
COUNTER_COLUMNS: tuple[str, ...] = (
    "wins_when_played", "wins_when_in_deck",
    "losses_when_played", "losses_when_in_deck",
)
#: Every column of ``winnability-labels.txt``, in its order.
LABEL_FILE_COLUMNS: tuple[str, ...] = (
    "card_name", *COUNTER_COLUMNS,
    *(f"{kind}_{label_name}" for label_name in LABELS for kind in ("raw", "shrunk")),
)

ALPHA_GRID: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
LOGIT_CLIP = 1e-3
SHRINKAGE_K = 20.0  # train-encoder --shrinkage-k default, used for the labels


# ── labels ──────────────────────────────────────────────────────────────


def load_labels(path: Path) -> dict[str, dict]:
    """``winnability-labels.txt`` → ``name -> {column: value}``.

    The four counters come back as ``int``; the eighteen raw/shrunk label cells
    as ``float`` or ``None`` (an empty cell means "no signal", not "neutral
    signal" — see the file-format contract in CLAUDE.md). The file is UTF-8;
    reading it as cp1252 crashes on accented card names.

    The path is a required argument: the table lives wherever the operator's
    training data does, which for this project is a NAS mount that a test run
    must not depend on. A file without every column of
    :data:`LABEL_FILE_COLUMNS` is refused (:func:`require_label_columns`).
    """
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split(";")
        require_label_columns(header, path)
        for line in handle:
            parts = line.rstrip("\n").split(";")
            if len(parts) == len(header):
                rows[parts[0]] = _parse_record(header, parts)
    return rows


def require_label_file(path: Path) -> None:
    """Refuse the ``winnability-labels.txt`` at ``path`` unless its header holds
    every column of :data:`LABEL_FILE_COLUMNS`; reads the header only."""
    with open(path, encoding="utf-8") as handle:
        require_label_columns(handle.readline().rstrip("\n").split(";"), path)


def require_label_columns(header: Sequence[str], path: Path) -> None:
    """Raise ``MissingCheckpointEntry`` naming every column of
    :data:`LABEL_FILE_COLUMNS` that the header of the ``winnability-labels.txt``
    at ``path`` lacks, so a file written under other column names is refused
    rather than read in part."""
    missing = [column for column in LABEL_FILE_COLUMNS if column not in header]
    if missing:
        from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry

        raise MissingCheckpointEntry(
            f"Winnability-label file {path} has no column "
            f"{', '.join(repr(column) for column in missing)}. "
            "Write it again with `sealed train-encoder`."
        )


def _parse_cell(key: str, value: str) -> int | float | None:
    if key in COUNTER_COLUMNS:
        return int(value)
    return float(value) if value != "" else None


def _parse_record(header: list[str], parts: list[str]) -> dict:
    return {
        key: _parse_cell(key, value)
        for key, value in zip(header[1:], parts[1:])
    }


def label_effective_n(record: dict, label_name: str, k: float = SHRINKAGE_K) -> float | None:
    """Effective observation count behind one label's cell, or None.

    ``played_rate`` and ``cast_lift`` read straight off the four counters. The
    remaining seven labels use denominators (the played-first, drew-first and
    per-color slices) that ``winnability-labels.txt`` does not carry, but every one of them is
    recoverable from the raw/shrunk pair: both share a numerator, so
    ``shrunk / raw == n / (n + k)`` and ``n = k · shrunk / (raw − shrunk)``.
    That identity degrades when the numerator is near zero (the cells are
    rounded to five decimals), so it is only used when ``|raw|`` is comfortably
    above the rounding floor; the fallback is ``n_in_deck / 2`` for the play
    score and the draw score (each game has exactly one side play first) and
    ``n_in_deck`` for a color lift.
    """
    in_deck = record["wins_when_in_deck"] + record["losses_when_in_deck"]
    if label_name == "played_rate":
        return float(in_deck)
    if label_name == "cast_lift":
        played = record["wins_when_played"] + record["losses_when_played"]
        return float(min(played, in_deck - played))

    if label_name in ("play_score", "draw_score"):
        cells = (record[f"raw_{label_name}"], record[f"shrunk_{label_name}"], in_deck / 2.0)
    else:
        cells = _color_cells(record, label_name, k)
    if cells is None:
        return None
    return _implied_n(*cells, k)


def _color_cells(
    record: dict, label_name: str, k: float,
) -> tuple[float | None, float | None, float] | None:
    """``(raw, shrunk, fallback)`` of a color lift, overall score added back."""
    in_deck = record["wins_when_in_deck"] + record["losses_when_in_deck"]
    color = label_name[-1]
    raw = record[f"raw_color_lift_{color}"]
    shrunk = record[f"shrunk_color_lift_{color}"]
    # color_lift subtracts the card's overall score, so undo that first.
    overall_numerator = record["wins_when_played"] - record["losses_when_played"]
    if in_deck == 0:
        return None
    if raw is not None:
        raw = raw + overall_numerator / in_deck
    if shrunk is not None:
        shrunk = shrunk + overall_numerator / (in_deck + k)
    return raw, shrunk, float(in_deck)


def _implied_n(
    raw: float | None, shrunk: float | None, fallback: float, k: float,
) -> float | None:
    if raw is None or shrunk is None:
        return None
    if abs(raw) < 5e-4 or raw == shrunk:
        return fallback
    ratio = shrunk / raw
    if not 0.0 < ratio < 1.0:
        return fallback
    return float(k * ratio / (1.0 - ratio))


def label_weight(n: float | None, k: float = SHRINKAGE_K) -> float:
    """Per-label sample weight ``n / (n + k)``; 0.0 for a dead cell."""
    if n is None or n <= 0:
        return 0.0
    return float(n / (n + k))


def build_label_table(
    names: Sequence[str],
    *,
    winnability_labels_path: Path,
    val_names: Collection[str] = (),
    shrinkage_k: float = SHRINKAGE_K,
) -> pd.DataFrame:
    """One label row per entry of ``names``, in that order.

    Row *i* describes ``names[i]``, so the table stays aligned with whatever
    embedding matrix the caller built from the same name list. A name with no
    row in the winnability-label file gets NaN labels and zero weights, which is
    exactly the mask :func:`fit_probes` drops — the caller does not have to
    pre-filter its cards.

    Columns are the ones :func:`fit_probes` reads (``split``, ``is_primary``,
    and a ``shrunk_<label>`` / ``w_<label>`` pair per label) plus the raw cells and
    counters for callers that want them. ``val_names`` names the validation
    split; every other name is ``train``. The split is a parameter rather than
    something recomputed here, because the split that makes a comparison honest
    belongs to the model being probed.
    """
    labels = load_labels(winnability_labels_path)
    val = set(val_names)
    rows = [
        _label_row(
            name, "val" if name in val else "train", labels.get(name), shrinkage_k,
        )
        for name in names
    ]
    table = pd.DataFrame(rows)
    _mark_primary(table)
    return table


def _label_row(name: str, split: str, record: dict | None, k: float) -> dict:
    row: dict = {"name": name, "split": split, "has_label": record is not None}
    if record is None:
        _fill_unlabelled(row)
    else:
        _fill_labelled(row, record, k)
    return row


def _fill_unlabelled(row: dict) -> None:
    for column in COUNTER_COLUMNS:
        row[column] = 0
    row["n_in_deck"] = 0
    row["n_played"] = 0
    for label_name in LABELS:
        row[f"raw_{label_name}"] = float("nan")
        row[f"shrunk_{label_name}"] = float("nan")
        row[f"n_{label_name}"] = 0.0
        row[f"w_{label_name}"] = 0.0


def _fill_labelled(row: dict, record: dict, k: float) -> None:
    row.update(record)
    row["n_in_deck"] = record["wins_when_in_deck"] + record["losses_when_in_deck"]
    row["n_played"] = record["wins_when_played"] + record["losses_when_played"]
    for label_name in LABELS:
        n = label_effective_n(record, label_name, k=k)
        row[f"n_{label_name}"] = n if n is not None else 0.0
        row[f"w_{label_name}"] = label_weight(n, k=k)


def _mark_primary(table: pd.DataFrame) -> None:
    """Add ``is_primary``: a repeated name keeps its busiest row as primary.

    A repeated name would fit the same card several times and weight it
    accordingly.
    """
    table["is_primary"] = True
    duplicated = table["name"].duplicated(keep=False)
    if duplicated.any():
        for _, group in table[duplicated].groupby("name"):
            keep = group["n_in_deck"].idxmax()
            table.loc[group.index.difference([keep]), "is_primary"] = False


# ── ridge probes ────────────────────────────────────────────────────────


def to_logit(p: np.ndarray, clip: float = LOGIT_CLIP) -> np.ndarray:
    q = np.clip(p, clip, 1.0 - clip)
    return np.log(q / (1.0 - q))


@dataclass
class LabelProbe:
    """One fitted ridge probe: its weights, an intercept, and its metrics."""

    label: str
    space: str            # "linear" or "logit" (played_rate only)
    coef: np.ndarray      # (embedding_dim,)
    intercept: float
    alpha: float
    n_fit: int
    metrics: dict = field(default_factory=dict)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        return embeddings @ self.coef + self.intercept


@dataclass
class ProbeSet:
    mode: str             # "fidelity" (all cards) or "honest" (train only)
    weighted: bool
    probes: dict[str, LabelProbe]

    @property
    def key(self) -> str:
        return f"{self.mode}_{'w' if self.weighted else 'u'}"


def ridge_solve(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, alphas: Sequence[float],
) -> dict[float, tuple[np.ndarray, float]]:
    """Weighted ridge for every alpha at once (one eigendecomposition).

    Centres X and y under the sample weights so the intercept is exact and
    unpenalised, forms the weighted Gram matrix once, and reuses its
    eigendecomposition across the alpha grid.
    """
    sw = w / w.sum()
    xm = sw @ X
    ym = float(sw @ y)
    Xc = X - xm
    yc = y - ym
    Xw = Xc * w[:, None]
    gram = Xc.T @ Xw
    rhs = Xw.T @ yc
    evals, evecs = np.linalg.eigh(gram)
    proj = evecs.T @ rhs
    out: dict[float, tuple[np.ndarray, float]] = {}
    for alpha in alphas:
        coef = evecs @ (proj / (evals + alpha))
        out[float(alpha)] = (coef, ym - float(xm @ coef))
    return out


def r_squared(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    """The coefficient of determination of ``pred`` for ``y`` under the weights
    ``w`` (equal when None); NaN when ``y`` is constant."""
    if w is None:
        w = np.ones_like(y)
    mean = float((w * y).sum() / w.sum())
    ss_res = float((w * (y - pred) ** 2).sum())
    ss_tot = float((w * (y - mean) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """The Pearson correlation of ``a`` and ``b``; NaN below two points."""
    if a.size < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@dataclass(frozen=True)
class AlphaSearch:
    """The cross-validation of the ridge penalty: folds, shuffle seed, grid."""

    folds: int = 5
    seed: int = 42
    alphas: Sequence[float] = ALPHA_GRID


def choose_alpha(
    X: np.ndarray, y: np.ndarray, w: np.ndarray,
    search: AlphaSearch = AlphaSearch(),
) -> tuple[float, float]:
    """K-fold CV over ``search.alphas`` (:data:`ALPHA_GRID` by default).

    Returns ``(alpha, cv_r2)``.
    """
    folds, alphas = search.folds, search.alphas
    rng = np.random.default_rng(search.seed)
    order = rng.permutation(len(y))
    parts = np.array_split(order, folds)
    scores = {float(a): 0.0 for a in alphas}
    for part in parts:
        mask = np.ones(len(y), dtype=bool)
        mask[part] = False
        fits = ridge_solve(X[mask], y[mask], w[mask], alphas)
        for alpha, (coef, b) in fits.items():
            pred = X[part] @ coef + b
            scores[alpha] += r_squared(y[part], pred, w[part]) / folds
    best = max(scores, key=lambda a: scores[a])
    return best, scores[best]


@dataclass(frozen=True)
class ProbeConfig:
    """What :func:`fit_probes` fits: mode, weighting, labels and the alpha search."""

    mode: str = "fidelity"
    weighted: bool = True
    labels: Sequence[str] = LABELS
    folds: int = 5
    alphas: Sequence[float] = ALPHA_GRID


@dataclass(frozen=True)
class _LabelCells:
    """One label's shrunk values, sample weights and the rows that carry both."""

    y_all: np.ndarray
    w_all: np.ndarray
    have: np.ndarray


class _ProbeFitter:
    """Fits the probes of one joined table and embedding matrix."""

    def __init__(
        self, join: pd.DataFrame, embeddings: np.ndarray, config: ProbeConfig,
    ) -> None:
        self.join = join
        self.embeddings = embeddings
        self.config = config
        self.primary = join["is_primary"].to_numpy()
        self.is_train = (join["split"] == "train").to_numpy()
        self.is_val = (join["split"] == "val").to_numpy()
        honest = config.mode == "honest"
        self.fit_base = self.primary & (
            self.is_train if honest else np.ones_like(self.primary)
        )

    def fit_label(self, label_name: str) -> dict[str, LabelProbe]:
        y_all = pd.to_numeric(
            self.join[f"shrunk_{label_name}"], errors="coerce"
        ).to_numpy(float)
        w_all = self.join[f"w_{label_name}"].to_numpy(float)
        cells = _LabelCells(y_all, w_all, np.isfinite(y_all) & (w_all > 0))
        spaces = [("linear", y_all)]
        if label_name == "played_rate":
            spaces.append(("logit", to_logit(y_all)))
        probes: dict[str, LabelProbe] = {}
        for space, target in spaces:
            name = label_name if space == "linear" else f"{label_name}@logit"
            probes[name] = self._fit_space(label_name, space, target, cells)
        return probes

    def _fit_space(
        self, label_name: str, space: str, target: np.ndarray, cells: _LabelCells,
    ) -> LabelProbe:
        config = self.config
        fit_mask = self.fit_base & cells.have
        X, y = self.embeddings[fit_mask], target[fit_mask]
        w = cells.w_all[fit_mask] if config.weighted else np.ones(fit_mask.sum())
        search = AlphaSearch(folds=config.folds, alphas=config.alphas)
        alpha, cv_r2 = choose_alpha(X, y, w, search)
        coef, b = ridge_solve(X, y, w, [alpha])[alpha]
        metrics = {"cv_r2": cv_r2, "in_sample_r2": r_squared(y, X @ coef + b, w)}
        metrics.update(self._split_metrics(target, (coef, b), cells))
        return LabelProbe(
            label=label_name, space=space, coef=coef, intercept=b, alpha=alpha,
            n_fit=int(fit_mask.sum()), metrics=metrics,
        )

    def _split_metrics(
        self, target: np.ndarray, fit: tuple[np.ndarray, float], cells: _LabelCells,
    ) -> dict:
        coef, b = fit
        metrics: dict = {}
        for split_name, split_mask in (("train", self.is_train), ("val", self.is_val)):
            m = self.primary & cells.have & split_mask
            if m.sum() < 2:
                continue
            pred = self.embeddings[m] @ coef + b
            mw = cells.w_all[m] if self.config.weighted else np.ones(int(m.sum()))
            metrics[f"{split_name}_r2"] = r_squared(target[m], pred, mw)
            metrics[f"{split_name}_pearson"] = pearson(target[m], pred)
            metrics[f"{split_name}_n"] = int(m.sum())
        return metrics


def fit_probes(
    join: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    config: ProbeConfig = ProbeConfig(),
) -> ProbeSet:
    """Ridge probes from an embedding matrix to each shrunk label.

    ``config.mode='fidelity'`` fits on every joined card — the read-off model
    for counterfactual edits, where generalization is not the claim.
    ``config.mode='honest'`` fits only on the train split, so its metrics on the
    val split are an unrecycled generalization number.

    ``config.weighted`` applies the training objective's ``n/(n+k)`` per-label
    sample weight. ``played_rate`` is fitted twice — linearly and in logit space
    (``played_rate@logit``), since a rate bounded in [0, 1] with mass near both
    ends is not a linear target.

    ``embeddings`` must be row-aligned with ``join``, which needs the columns
    :func:`build_label_table` produces.
    """
    if config.mode not in ("fidelity", "honest"):
        raise ValueError(
            f"mode must be 'fidelity' or 'honest', got {config.mode!r}"
        )
    fitter = _ProbeFitter(join, embeddings, config)
    probes: dict[str, LabelProbe] = {}
    for label_name in config.labels:
        probes.update(fitter.fit_label(label_name))
    return ProbeSet(mode=config.mode, weighted=config.weighted, probes=probes)
