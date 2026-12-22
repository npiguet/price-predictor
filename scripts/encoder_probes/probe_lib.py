"""Shared harness for gen-4 sealed card-encoder interpretability probes.

Loads the production sealed encoder once, joins the per-card winnability
labels to the converted card text and its cached ``.npz`` embedding,
reconstructs the encoder's own seed-42 training set and validation set, and fits ridge
probes from the 512-dim pooled card vector to each of the nine shrunk labels.

Also provides the counterfactual scaffolding the later probes need:
re-encoding of edited card text (bit-exact against the cache in ``exact``
mode), a placebo-edit family that changes text without changing meaning,
a nearest-neighbour manifold gate over the full card embeddings, and the
read-off of edited texts in label-SD units.

All probe scripts import from this module; importing it also puts
``scripts/`` on the path, so a probe can reach ``_lib`` after it. Every input
and output path comes from the command line (``probe_parser``,
``EncoderPaths.from_args``); generated artifacts go to ``--out-dir``, and
nothing here reads or writes a fixed location. The paths, the join, the
encoder, card embeddings, the equivalence classes and the placebo edits
live in the ``probe_*`` modules beside this one; this module imports their
names back, so a probe reaches all of them as ``probe_lib.<name>``.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, fields
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from price_predictor.application.ridge_probes import (  # noqa: F401
    ALPHA_GRID,
    AlphaSearch,
    LabelProbe,
    ProbeConfig,
    ProbeSet,
    choose_alpha,
    fit_probes,
    pearson,
    r_squared,
    ridge_solve,
    to_logit,
)
from price_predictor.application.winnability_label_file import LABELS  # noqa: F401
from price_predictor.domain.card_text import ConvertedCardText
from price_predictor.infrastructure.tokenizer_store import load_tokenizer  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.jsonio import plain, write_json  # noqa: E402
from _lib.probe_run import add_out_dir_argument  # noqa: E402
from _lib.stats import Resample, bootstrap_ci, wls  # noqa: E402
from probe_classes import equivalence_classes, variance_decomposition  # noqa: E402, F401
from probe_embeddings import (  # noqa: E402, F401
    corpus_embedding_matrix,
    corpus_key,
    load_embedding_matrix,
    manifold_distance,
)
from probe_encoder import POOLED_VECTOR_DIM, EncoderRunner, read_text  # noqa: E402, F401
from probe_join import (  # noqa: E402, F401
    build_join,
    build_name_index,
    load_labels,
    reconstruct_split,
    resolve_card_file,
)
from probe_pairwise_scale import (  # noqa: E402, F401
    CarrierGroups,
    bootstrap_scales,
    fit_scale,
)
from probe_paths import (  # noqa: E402, F401
    EncoderPaths,
    add_cards_arguments,
    add_encoder_arguments,
    add_join_arguments,
)
from probe_placebo import placebo_edits, subtype_frequencies  # noqa: E402, F401

# The ridge harness and the per-label weighting live in
# ``price_predictor.application.ridge_probes``, the label reader in
# ``winnability_label_file`` beside it, so the effects decodability
# battery can import them too; the probe scripts reach them through here.

# Label SDs every probe quotes effects in (one shared figure for the five
# color_lift labels): the corpus SDs of the shrunk labels, the "label-SD ruler"
# of experiments/2026-08-28-encoder-preferences.md. And the real-card p95
# nearest-neighbour cosine distance (p0_report) beyond which an edit is
# off-manifold.
SD = {"play_score": 0.06181, "played_rate": 0.1247, "color_lift": 0.024}
MANIFOLD_GATE = 0.35325


def probe_parser(description: str | None, *, encoder: bool = False) -> argparse.ArgumentParser:
    """The flags every frame-reading probe takes: the join table's inputs, the
    encoder's checkpoint and vocabulary when ``encoder``, and ``--out-dir``."""
    parser = argparse.ArgumentParser(description=description)
    add_join_arguments(parser)
    if encoder:
        add_encoder_arguments(parser)
    add_out_dir_argument(parser)
    return parser


def load_frame(paths: EncoderPaths, *, features: bool = True, text: bool = False) -> pd.DataFrame:
    """The primary rows of the join table — the frame every probe analyses.

    ``features`` merges in the ``card_table.pkl`` columns the join table
    lacks, keyed by the table's ``card_name`` (kept as a column). ``text``
    adds ``text``: the card's converted text without its ``name:`` line,
    which is what the encoder reads.
    """
    frame = build_join(paths)
    frame = frame[frame["is_primary"]].reset_index(drop=True)
    if features:
        table = pd.read_pickle(paths.card_table)
        extra = [c for c in table.columns if c not in set(frame.columns) | {"card_name"}]
        table = table[["card_name", *extra]].drop_duplicates("card_name")
        frame = frame.merge(table, left_on="name", right_on="card_name", how="left")
    if text:
        frame["text"] = [ConvertedCardText(read_text(p)).without_name_line()
                         for p in frame["txt_path"]]
    return frame


def num(frame: pd.DataFrame, col: str, fill: float | None = None) -> np.ndarray:
    """A frame column as floats: unparseable cells NaN, or ``fill`` when given."""
    v = pd.to_numeric(frame[col], errors="coerce")
    return (v if fill is None else v.fillna(fill)).to_numpy(float)


def flag(frame: pd.DataFrame, col: str) -> np.ndarray:
    """A yes/no frame column as bools, a missing cell read as no."""
    return frame[col].fillna(False).astype(bool).to_numpy()


def mv_controls(frame: pd.DataFrame, *, creature: bool = False, statline: bool = False,
                instant: bool = False) -> list[np.ndarray]:
    """The mana-value controls of a feature regression: MV and MV² (a missing
    MV read as 0), then with ``creature`` the creature flag, with
    ``statline`` power and toughness (missing read as 0), with ``instant``
    the instant flag."""
    mv = num(frame, "mv", 0)
    out = [mv, mv ** 2]
    if creature:
        out.append(num(frame, "is_creature", 0))
    if statline:
        out += [num(frame, "power", 0), num(frame, "toughness", 0)]
    if instant:
        out.append(flag(frame, "is_instant").astype(float))
    return out


@dataclass(frozen=True)
class Label:
    """One label's shrunk values, its sample weight, and the rows carrying both."""

    y: np.ndarray
    w: np.ndarray
    have: np.ndarray

    def __iter__(self):
        return iter((self.y, self.w, self.have))


def label(frame: pd.DataFrame, label_name: str) -> Label:
    y = num(frame, f"shrunk_{label_name}")
    w = num(frame, f"w_{label_name}")
    return Label(y, w, np.isfinite(y) & (w > 0))


@dataclass(frozen=True)
class FeatureDesign:
    """A feature flag per row and the control columns its effect is fitted over."""

    is_feature: np.ndarray
    controls: list[np.ndarray]


def effect(df: pd.DataFrame, design: FeatureDesign, ycol: str,
           wcol: str = "w_play_score") -> dict:
    """WLS coefficient (HC0 SE) of the design's feature on ``ycol`` over its
    controls, rows weighted by ``wcol``."""
    is_feature = design.is_feature
    y = num(df, ycol)
    w = df[wcol].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), is_feature.astype(float)] + design.controls)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & (w > 0)
    if ok.sum() < 30 or is_feature[ok].sum() < 10:
        return {"n": int(is_feature[ok].sum()), "beta": np.nan, "se": np.nan}
    fit = wls(X[ok], y[ok], w[ok])
    return {"n": int(is_feature[ok].sum()), "beta": float(fit.beta[1]), "se": float(fit.se[1])}


def with_predictions(paths: EncoderPaths, j: pd.DataFrame) -> pd.DataFrame:
    """``j`` with the fidelity probes' predictions (``pred_sp``, ``pred_pr``) and
    the shrunk labels (``label_sp``, ``label_pr``), all in label-SD units."""
    j = j.copy()
    P = predict_sd(paths, load_embedding_matrix(j["name"].tolist(), j))
    j["pred_sp"] = P["play_score"].to_numpy()
    j["pred_pr"] = P["played_rate"].to_numpy()
    j["label_sp"] = num(j, "shrunk_play_score") / SD["play_score"]
    j["label_pr"] = num(j, "shrunk_played_rate") / SD["played_rate"]
    return j


def save_probes(probe_set: ProbeSet, directory: Path) -> Path:
    path = directory / f"probes_{probe_set.key}.pkl"
    with open(path, "wb") as f:
        pickle.dump(probe_set, f)
    return path


def load_probes(mode: str, weighted: bool, directory: Path) -> ProbeSet:
    key = f"{mode}_{'w' if weighted else 'u'}"
    with open(directory / f"probes_{key}.pkl", "rb") as f:
        return pickle.load(f)


def predict_labels(
    embeddings: np.ndarray, probe_set: ProbeSet,
) -> pd.DataFrame:
    """Every probe in ``probe_set`` applied to ``embeddings``.

    Returns one column per probe (``played_rate@logit`` stays in logit
    space — invert with a sigmoid if you want a rate).
    """
    return pd.DataFrame({
        name: probe.predict(embeddings) for name, probe in probe_set.probes.items()
    })


def probe_metrics_frame(probe_sets: Iterable[ProbeSet]) -> pd.DataFrame:
    rows = []
    for ps in probe_sets:
        for name, probe in ps.probes.items():
            row = {"mode": ps.mode, "weighted": ps.weighted, "probe": name,
                   "alpha": probe.alpha, "n_fit": probe.n_fit}
            row.update(probe.metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def ridge_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """Ridge with alpha chosen by 5-fold CV, as ``fit_probes`` chooses it.

    Returns ``(alpha, cv_r2, coef, intercept)``.
    """
    w = np.ones(len(y)) if w is None else w
    alpha, cv_r2 = choose_alpha(X, y, w, AlphaSearch(folds=5))
    coef, b = ridge_solve(X, y, w, [alpha])[alpha]
    return alpha, cv_r2, coef, b


@dataclass(frozen=True)
class RidgeSplit:
    """A training part and a test part of one ridge fit; ``w_tr`` weights the training rows."""

    X_tr: np.ndarray
    y_tr: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    w_tr: np.ndarray | None = None


def ridge_fit_eval(split: RidgeSplit):
    """Ridge fitted on the training part; returns ``(r2_te, alpha, coef, b)``."""
    alpha, _, coef, b = ridge_fit(split.X_tr, split.y_tr, split.w_tr)
    return r_squared(split.y_te, split.X_te @ coef + b), alpha, coef, b


@dataclass(frozen=True)
class HonestSplit:
    """The encoder's training and validation masks over the rows, and the rows ``keep``
    admits (all of them when ``None``)."""

    is_training: np.ndarray
    is_validation: np.ndarray
    keep: np.ndarray | None = None


def honest_ridge(X: np.ndarray, y: np.ndarray, split: HonestSplit) -> dict:
    """Unweighted ridge fitted on the encoder's training set, scored on its validation set.

    Comparable to the p0 honest/unweighted table; ``validation_r2`` is the number
    to report.
    """
    keep = np.ones(len(y), dtype=bool) if split.keep is None else split.keep
    good = keep & np.isfinite(y)
    tr = good & split.is_training
    va = good & split.is_validation
    alpha, cv_r2, coef, b = ridge_fit(X[tr], y[tr])
    pred_va = X[va] @ coef + b
    return {
        "alpha": alpha,
        "cv_r2": cv_r2,
        "training_r2": r_squared(y[tr], X[tr] @ coef + b),
        "validation_r2": r_squared(y[va], pred_va),
        "validation_pearson": pearson(y[va], pred_va),
        "n_training": int(tr.sum()),
        "n_validation": int(va.sum()),
        "coef": coef,
        "intercept": b,
        "validation_mask": va,
        "validation_pred": pred_va,
    }


# ── counterfactual read-off ─────────────────────────────────────────────


# Memoized per ``EncoderPaths``: a script loads each of these once.


@functools.cache
def runner(paths: EncoderPaths) -> EncoderRunner:
    return EncoderRunner(*paths.encoder())


@functools.cache
def fidelity_probes(paths: EncoderPaths) -> ProbeSet:
    return load_probes("fidelity", True, paths.out_dir)


@functools.cache
def reference_cloud(paths: EncoderPaths) -> tuple[list[str], np.ndarray]:
    return corpus_embedding_matrix(paths.cards_path, paths.corpus_matrix)


def predict_sd(paths: EncoderPaths, embeddings: np.ndarray) -> pd.DataFrame:
    """Fidelity-probe predictions, ``play_score``/``played_rate`` in label-SD units."""
    pred = predict_labels(embeddings, fidelity_probes(paths))
    return pd.DataFrame({
        "play_score": pred["play_score"] / SD["play_score"],
        "played_rate": pred["played_rate"] / SD["played_rate"],
        "cast_lift": pred["cast_lift"],
    })


@dataclass(frozen=True)
class Scored:
    """Read-off of a batch of texts, index-aligned: both headline labels in
    label-SD units, the manifold distance and the nearest real card's row."""

    sp: np.ndarray
    pr: np.ndarray
    dist: np.ndarray
    nearest: np.ndarray

    def _map(self, fn) -> Scored:
        return Scored(*(fn(getattr(self, f.name)) for f in fields(self)))

    def reshape(self, *shape: int) -> Scored:
        return self._map(lambda a: a.reshape(*shape))

    def __getitem__(self, key) -> Scored:
        return self._map(lambda a: a[key])

    @property
    def off(self) -> np.ndarray:
        return self.dist > MANIFOLD_GATE


def score_texts(paths: EncoderPaths, texts: Sequence[str]) -> Scored:
    """Encode edited card texts in one batched pass and read both labels off them."""
    emb = runner(paths).encode_texts(list(texts), batch_size=96)
    pred = predict_sd(paths, emb)
    dist, nearest = manifold_distance(emb, reference_cloud(paths)[1])
    return Scored(pred["play_score"].to_numpy(), pred["played_rate"].to_numpy(),
                  dist, nearest)


@dataclass(frozen=True)
class Variant:
    """One edited text of a frame card: ``family`` groups the edits, ``row`` is
    the card's frame row and ``variant`` names the edit."""

    family: str
    row: int
    variant: str
    text: str


def placebo_variants(base: Variant, freq: Counter, prefix: str = "") -> list[Variant]:
    """The placebo edits (:func:`placebo_edits`) that apply to ``base``'s text, each a
    variant of the same card named ``prefix`` and the edit's name."""
    return [Variant(base.family, base.row, f"{prefix}{key}", text)
            for key, text in placebo_edits(base.text, freq).items() if text is not None]


def score_variants(paths: EncoderPaths, variants: Sequence[Variant], frame: pd.DataFrame,
                   *, distance: bool = True) -> pd.DataFrame:
    """Encode the variants in one batched pass and read the fidelity probes off them.

    One row per variant: ``family``, ``row``, ``variant``, the card's ``name``,
    ``play_score`` and ``played_rate`` in label units, and with ``distance``
    the ``manifold_dist`` of the edited embedding.
    """
    emb = runner(paths).encode_texts([v.text for v in variants], batch_size=96)
    print(f"encoded {len(variants)} variants on {runner(paths).device}", flush=True)
    pred = predict_labels(emb, fidelity_probes(paths))
    rows = [v.row for v in variants]
    out = pd.DataFrame({
        "family": [v.family for v in variants], "row": rows,
        "variant": [v.variant for v in variants],
        "name": frame["name"].iloc[rows].to_numpy(),
        "play_score": pred["play_score"].to_numpy(),
        "played_rate": pred["played_rate"].to_numpy(),
    })
    if distance:
        out["manifold_dist"] = manifold_distance(emb, reference_cloud(paths)[1])[0]
    return out


def label_ci(values: np.ndarray, lo_key: str, hi_key: str) -> dict:
    """The seeded bootstrap CI of ``values``' mean, as ``{lo_key: lo, hi_key: hi}``."""
    lo, hi = bootstrap_ci(values, Resample(seed=7))
    return {lo_key: lo, hi_key: hi}


def mean_ci(delta: np.ndarray, key: str = "mean_sd", n_boot: int = 4000) -> dict:
    """``{key: mean, ci_lo, ci_hi}`` of a paired per-card difference."""
    lo, hi = bootstrap_ci(delta, Resample(n_boot=n_boot, seed=7))
    return {key: float(np.mean(delta)), "ci_lo": lo, "ci_hi": hi}


@dataclass(frozen=True)
class ArmDelta:
    """A paired arm-minus-arm difference per base card: the headline ``delta``,
    the played_rate shift ``pr_delta`` and the edited arm's off-manifold mask ``off``."""

    delta: np.ndarray
    pr_delta: np.ndarray | None = None
    off: np.ndarray | None = None


@dataclass(frozen=True)
class ContrastStyle:
    """The column names of a result row and the bootstrap size of its interval."""

    key: str = "mean_sd"
    pr_key: str = "delta_pr"
    n_boot: int = 4000


def contrast_row(arm: ArmDelta, style: ContrastStyle = ContrastStyle(),
                 lead: Mapping[str, object] | None = None) -> dict:
    """One paired arm-minus-arm result row over the base cards.

    ``lead`` names the contrast; ``arm.pr_delta`` and ``arm.off`` add the
    played_rate shift and the off-manifold share.
    """
    delta = arm.delta
    row = {**(lead or {}), "n": len(delta), **mean_ci(delta, style.key, style.n_boot),
           "frac_pos": float((delta > 0).mean())}
    if arm.pr_delta is not None:
        row[style.pr_key] = float(arm.pr_delta.mean())
    if arm.off is not None:
        row["off_manifold"] = float(np.mean(arm.off))
    return row


def score_arms(paths: EncoderPaths, bases: Sequence[int], arms: Sequence, edit) -> Scored:
    """Every base card under every arm, read in one batch: ``edit(base, arm)``
    gives a text, and the result is shaped ``(len(bases), len(arms))``."""
    return score_texts(paths, [edit(b, a) for b in bases for a in arms]).reshape(
        len(bases), len(arms))


@dataclass(frozen=True)
class ContrastPlan:
    """Which arm columns :func:`contrasts` reads against which reference column.

    ``cols`` defaults to the columns after the first, one per label; each row
    names its arm under ``field``, after any extra ``lead`` columns.
    """

    labels: Sequence
    cols: Sequence[int] | None = None
    ref: int = 0
    field: str = "contrast"
    style: ContrastStyle = ContrastStyle()
    lead: Mapping[str, object] = dataclass_field(default_factory=dict)


def contrasts(S: Scored, plan: ContrastPlan) -> list[dict]:
    """One :func:`contrast_row` per arm column against the ``plan.ref`` column."""
    cols = range(1, len(plan.labels) + 1) if plan.cols is None else plan.cols
    ref = plan.ref
    return [contrast_row(ArmDelta(S.sp[:, c] - S.sp[:, ref], S.pr[:, c] - S.pr[:, ref],
                                  S.off[:, c]),
                         plan.style, {**plan.lead, plan.field: label})
            for c, label in zip(cols, plan.labels)]


def write_table(tab: pd.DataFrame | Sequence[dict], path: Path) -> None:
    """Write a result table to ``path`` and print it."""
    tab = pd.DataFrame(tab)
    tab.to_csv(path, index=False)
    print(tab.to_string(index=False), flush=True)


def write_summary(summary: dict, path: Path, *, indent: int = 2) -> None:
    """Write a summary JSON to ``path`` and print it."""
    write_json(path, summary, indent=indent)
    print(json.dumps(plain(summary), indent=indent), flush=True)
