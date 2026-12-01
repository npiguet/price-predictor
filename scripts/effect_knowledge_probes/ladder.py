"""The read-out ladder: rung features, the two probes, folds and the share (FR-080–083).

A target that depends on the board is read at six rungs:

====  ==========================================================================
0     the trunk's raw input features, every ``e`` zeroed
1     rung 0 plus the acting ``e``, the target entity's pooled ``e`` and the
      partner's ``e`` (a trigger's cause, a blocker's attacker)
1w    rung 1 with each ``e`` replaced by a fixed random vector per text
1o    rung 0 plus the script values the target depends on
2     the trunk's output at ``[ACT]`` or at the target's ``[CARD]`` slot
3     the model's own head prediction, with no probe
====  ==========================================================================

Rungs 0 to 2 each fit a linear probe and an MLP with hyperparameters fixed here
for every checkpoint, so a difference between two checkpoints is the models'
and not the probe's. Folds are assigned by group and never split one: an
ability text for a target read at ``[ACT]``, a card for a target that pools a
card's lines (FR-082).

Features for every rung come from one batched forward pass per stratum and are
held on the host (``ladder_features``); the probes then fit on the cached arrays.

Nothing here does work at import time.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from effect_knowledge_probes.common import stable_hash
from effect_knowledge_probes.vocabulary import PROBE_TYPES, ProbeType, Rung, TargetKind
from effects.domain.probe_readouts import item_score

# ── constants fixed in code (research.md § Constants fixed in code) ─────

#: The share is reported only where rung 3 exceeds rung 0 by this much.
MIN_GAP = 0.05
FOLDS = 5
SEED = 42
LINEAR_C = 1.0
RIDGE_ALPHA = 1.0
MLP_HIDDEN = 256
MLP_LAYERS = 2
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_BATCH = 512
MLP_EPOCHS = 30
BOOTSTRAP_RESAMPLES = 1000
CI_LEVEL = 0.95

PROBED_RUNGS: tuple[Rung, ...] = (Rung.RAW, Rung.E, Rung.WIDTH, Rung.VALUES, Rung.TRUNK)


# ── folds, the width control, scores ────────────────────────────────────


def fold_assignment(groups, folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Each item's fold, so that no group falls on both sides of any fold.

    Groups are shuffled once by a seeded permutation of their sorted names and
    dealt round-robin, which keeps the fold sizes even in groups rather than in
    items and makes the assignment a function of the group names alone.
    """
    groups = np.asarray(groups, dtype=object)
    unique = sorted(set(groups.tolist()))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {unique[index]: rank % folds for rank, index in enumerate(order)}
    return np.array([fold_of[g] for g in groups], dtype=np.int64)


def width_vector(text: str, width: int, seed: int = SEED) -> np.ndarray:
    """Rung 1w's stand-in for ``e``: a fixed random vector per text.

    A function of the text and the seed only, so one text gets one vector across
    records and runs. Where the folds split by acting text it carries nothing from
    one text to another and measures width alone. Card-level targets fold by the
    target's card instead, so there one acting text can sit on both sides of a
    split and the vector names it, letting a probe learn that text's usual answer.
    """
    rng = np.random.default_rng([seed, stable_hash(text)])
    return rng.standard_normal(width).astype(np.float32)


#: Standardized features are clipped here, as the embedding probes clip theirs:
#: one extreme value in a test fold would otherwise decide its score alone.
FEATURE_CLIP = 5.0


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0
    return (np.clip((train - mean) / std, -FEATURE_CLIP, FEATURE_CLIP),
            np.clip((test - mean) / std, -FEATURE_CLIP, FEATURE_CLIP))


# ── the two probes ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class ProbeProblem:
    """One probe fit's data: features, labels, fold per item, kind and sample weights."""

    X: np.ndarray
    y: np.ndarray
    folds: np.ndarray
    kind: TargetKind
    weight: np.ndarray | None = None


@dataclass(frozen=True)
class _Fold:
    """One fold's standardized train and test features and its training labels."""

    Xtr: np.ndarray
    Xte: np.ndarray
    ytr: np.ndarray
    weight: np.ndarray | None
    number: int
    kind: TargetKind


@dataclass(frozen=True)
class MlpOptions:
    """What :func:`mlp_oof` takes beside the problem."""

    hidden: int = MLP_HIDDEN
    epochs: int = MLP_EPOCHS
    device: str | None = None


def _out_of_fold(problem: ProbeProblem, fit) -> np.ndarray:
    """Each item's prediction from ``fit`` on the folds that do not hold it."""
    out = np.full(len(problem.y), np.nan)
    for fold in np.unique(problem.folds):
        train, test = problem.folds != fold, problem.folds == fold
        Xtr, Xte = _standardize(problem.X[train], problem.X[test])
        weight = None if problem.weight is None else problem.weight[train]
        out[test] = fit(_Fold(Xtr, Xte, problem.y[train], weight, int(fold), problem.kind))
    return out


def _single_class_rate(fold: _Fold) -> float | None:
    """The base rate of a yes/no training fold holding one class, else None."""
    if fold.kind != TargetKind.BINARY or len(np.unique(fold.ytr)) >= 2:
        return None
    return float(fold.ytr.mean()) if len(fold.ytr) else 0.5


def _linear_fit(fold: _Fold):
    from sklearn.linear_model import LogisticRegression, Ridge

    constant = _single_class_rate(fold)
    if constant is not None:
        return constant
    if fold.kind == TargetKind.BINARY:
        model = LogisticRegression(C=LINEAR_C, max_iter=1000)
        model.fit(fold.Xtr, fold.ytr, sample_weight=fold.weight)
        return model.decision_function(fold.Xte)
    model = Ridge(alpha=RIDGE_ALPHA).fit(fold.Xtr, fold.ytr, sample_weight=fold.weight)
    return model.predict(fold.Xte)


def linear_oof(problem: ProbeProblem) -> np.ndarray:
    """Out-of-fold predictions of the linear probe, features standardized per fold.

    Logistic regression (L2, C = 1) for a yes/no target, ridge (α = 1) for an
    amount. A training fold holding one class predicts that class's base rate.
    """
    return _out_of_fold(problem, _linear_fit)


def _target_scale(kind: TargetKind, ytr: np.ndarray) -> tuple[float, float]:
    """The mean and spread an amount is trained in; a yes/no target is not scaled."""
    if kind == TargetKind.BINARY:
        return 0.0, 1.0
    return ytr.mean(), ytr.std() or 1.0


class _Trainer:
    """One MLP and its optimizer, trained on one fold's tensors."""

    def __init__(self, model, tensors, kind: TargetKind) -> None:
        import torch

        self.model = model
        self.xt, self.yt, self.wt = tensors
        self.kind = kind
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
        )

    def run(self, epochs: int, generator, device: str) -> None:
        import torch

        for _ in range(epochs):
            order = torch.randperm(len(self.yt), generator=generator).to(device)
            for start in range(0, len(self.yt), MLP_BATCH):
                self._step(order[start : start + MLP_BATCH])

    def _loss(self, logits, index):
        from torch import nn

        if self.kind == TargetKind.BINARY:
            return nn.functional.binary_cross_entropy_with_logits(
                logits, self.yt[index], weight=self.wt[index])
        return (self.wt[index] * (logits - self.yt[index]) ** 2).mean()

    def _step(self, index) -> None:
        logits = self.model(self.xt[index]).squeeze(-1)
        loss = self._loss(logits, index)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def _clip_to_training(prediction: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    """An amount is predicted within one span of what training saw: on a small
    fold the network can extrapolate by orders of magnitude."""
    low, high = ytr.min(), ytr.max()
    span = max(high - low, 1.0)
    return np.clip(prediction, low - span, high + span)


class _MlpFit:
    """The MLP probe's fit on one fold, on one device."""

    def __init__(self, options: MlpOptions) -> None:
        import torch

        self.options = options
        self.device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _network(self, width: int):
        from torch import nn

        layers: list[nn.Module] = []
        for _ in range(MLP_LAYERS):
            layers += [nn.Linear(width, self.options.hidden), nn.ReLU()]
            width = self.options.hidden
        layers.append(nn.Linear(width, 1))
        return nn.Sequential(*layers).to(self.device)

    def _tensor(self, values):
        import torch

        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def _tensors(self, fold: _Fold, ytr: np.ndarray, scale: tuple[float, float]):
        weight = np.ones(len(ytr)) if fold.weight is None else fold.weight
        return (self._tensor(fold.Xtr), self._tensor((ytr - scale[0]) / scale[1]),
                self._tensor(weight))

    def __call__(self, fold: _Fold):
        import torch

        constant = _single_class_rate(fold)
        if constant is not None:
            return constant
        ytr = fold.ytr.astype(np.float64)
        scale = _target_scale(fold.kind, ytr)
        torch.manual_seed(SEED + fold.number)
        model = self._network(fold.Xtr.shape[1])
        trainer = _Trainer(model, self._tensors(fold, ytr, scale), fold.kind)
        generator = torch.Generator().manual_seed(SEED + fold.number)
        trainer.run(self.options.epochs, generator, self.device)
        with torch.no_grad():
            pred = model(self._tensor(fold.Xte))
        prediction = pred.squeeze(-1).cpu().numpy() * scale[1] + scale[0]
        return prediction if fold.kind == TargetKind.BINARY else _clip_to_training(prediction, ytr)


def mlp_oof(problem: ProbeProblem, options: MlpOptions = MlpOptions()) -> np.ndarray:
    """Out-of-fold predictions of the MLP probe.

    Two hidden layers of ``hidden`` units with ReLU, AdamW at a fixed learning
    rate and weight decay, fixed batch and epoch counts. Tests pass a small
    ``hidden`` and the CPU; every real run uses the defaults on the GPU.
    """
    return _out_of_fold(problem, _MlpFit(options))


def probe_oof(problem: ProbeProblem, probe_type: ProbeType = ProbeType.LINEAR,
              mlp_options: MlpOptions = MlpOptions()) -> np.ndarray:
    """The linear or the MLP probe's out-of-fold predictions on ``problem``;
    ``mlp_options`` go to the MLP only."""
    if probe_type == ProbeType.LINEAR:
        return linear_oof(problem)
    return mlp_oof(problem, mlp_options)


# ── the share ───────────────────────────────────────────────────────────


def share(rung0: float, rung1: float, rung3: float,
          min_gap: float = MIN_GAP) -> float | None:
    """``(rung 1 − rung 0) / (rung 3 − rung 0)``, or None under the minimum gap.

    Below the gap the denominator is near zero and the ratio means nothing, so
    it is not reported at all rather than reported as noise.
    """
    if not all(np.isfinite(v) for v in (rung0, rung1, rung3)):
        return None
    gap = rung3 - rung0
    if gap < min_gap:
        return None
    return float((rung1 - rung0) / gap)


@dataclass(frozen=True)
class BootstrapOptions:
    """What :func:`bootstrap_share` takes beside the columns."""

    resamples: int = BOOTSTRAP_RESAMPLES
    seed: int = SEED


@dataclass(frozen=True)
class BootstrapColumns:
    """The columns a share is read from, one item per row: the labels, rung 0's and
    rung 1's out-of-fold predictions, rung 3's prediction, each item's group and
    the sample weights. :meth:`share_at` reads the share on a resample."""

    kind: TargetKind
    y: np.ndarray
    oof0: np.ndarray
    oof1: np.ndarray
    pred3: np.ndarray
    groups: np.ndarray
    weight: np.ndarray | None = None

    def share_at(self, index: np.ndarray) -> float | None:
        w = None if self.weight is None else self.weight[index]
        y = self.y[index]
        return share(item_score(self.kind, y, self.oof0[index], w),
                     item_score(self.kind, y, self.oof1[index], w),
                     item_score(self.kind, y, self.pred3[index], w))


def _resampled_shares(sample: BootstrapColumns, options: BootstrapOptions) -> list[float]:
    """The share on each group resample where it is defined."""
    groups = np.asarray(sample.groups, dtype=object)
    unique = sorted(set(groups.tolist()))
    members = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    rng = np.random.default_rng(options.seed)
    values = []
    for _ in range(options.resamples):
        drawn = rng.integers(0, len(unique), len(unique))
        value = sample.share_at(np.concatenate([members[unique[d]] for d in drawn]))
        if value is not None:
            values.append(value)
    return values


def bootstrap_share(columns: BootstrapColumns,
                    options: BootstrapOptions = BootstrapOptions()) -> tuple[float, float] | None:
    """The share's 95% interval over groups resampled with replacement.

    Resampled by group rather than by item, because items of one text are not
    independent: a text seen in fifty records would otherwise count fifty times.
    A resample whose gap falls under the minimum is skipped, so the interval is
    over resamples where the share is defined.
    """
    values = _resampled_shares(columns, options)
    if not values:
        return None
    tail = (1.0 - CI_LEVEL) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return float(low), float(high)


@dataclass
class LadderInput:
    """One target's items in one stratum: features per rung and the labels."""

    kind: TargetKind
    y: np.ndarray
    groups: np.ndarray
    features: dict[Rung, np.ndarray]
    rung3: np.ndarray | None = None
    weight: np.ndarray | None = None
    #: Per-layer trunk outputs, when ``--per-layer`` asked for them.
    layers: list[np.ndarray] = field(default_factory=list)


class _Fitter:
    """Both probe types on one target's folds, and their scores."""

    def __init__(self, data: LadderInput, mlp_options: MlpOptions) -> None:
        self.data = data
        self.folds = fold_assignment(data.groups)
        self.mlp_options = mlp_options

    def predictions(self, X: np.ndarray) -> dict[str, np.ndarray]:
        data = self.data
        problem = ProbeProblem(X, data.y, self.folds, data.kind, data.weight)
        return {probe_type: probe_oof(problem, probe_type, self.mlp_options)
                for probe_type in PROBE_TYPES}

    def scores(self, predictions: dict[str, np.ndarray]) -> dict[str, float]:
        data = self.data
        return {probe_type: item_score(data.kind, data.y, prediction, data.weight)
                for probe_type, prediction in predictions.items()}


def _share_entry(data: LadderInput, scores: tuple, oofs: tuple, bootstrap: int) -> dict | None:
    """One probe type's share and its interval; None under the minimum gap.

    ``scores`` are rung 0's, rung 1's and rung 3's; ``oofs`` rung 0's and rung 1's
    out-of-fold predictions.
    """
    value = share(*scores)
    if value is None:
        return None
    ci = bootstrap_share(
        BootstrapColumns(data.kind, data.y, oofs[0], oofs[1], data.rung3, data.groups,
                         data.weight),
        BootstrapOptions(resamples=bootstrap),
    ) if bootstrap else None
    return {"value": value, "ci": list(ci) if ci else None}


def _shares(data: LadderInput, rungs: dict, oof: dict, bootstrap: int) -> dict:
    """Each probe type's share, pairing rungs 0 and 1 of that type with rung 3."""
    if Rung.RAW not in oof or Rung.E not in oof:
        return {}
    rung3 = rungs[Rung.HEAD][HEAD_SCORE]
    shares = {}
    for probe_type in PROBE_TYPES:
        scores = (rungs[Rung.RAW][probe_type], rungs[Rung.E][probe_type], rung3)
        oofs = (oof[Rung.RAW][probe_type], oof[Rung.E][probe_type])
        shares[probe_type] = _share_entry(data, scores, oofs, bootstrap)
    return shares


def _per_layer(data: LadderInput, fitter: _Fitter) -> list[dict]:
    return [{"layer": depth, **fitter.scores(fitter.predictions(X))}
            for depth, X in enumerate(data.layers)]


#: Rung 3's one score, the model's own, under this name beside the probe types'.
HEAD_SCORE = "model"


@dataclass(frozen=True)
class LadderResult:
    """One ladder's scores: ``rungs`` maps each rung to its scores by probe type
    (rung 3's by :data:`HEAD_SCORE`), ``share`` each probe type's share of the
    gap closed by ``e`` (None where no type has one). A line ladder adds rung 2
    over the lines seen acting (``n_acting``), the pair ladder its ``grouping``."""

    n: int
    rungs: dict[Rung, dict[str, float]]
    share: dict | None = None
    per_layer: list[dict] | None = None
    n_acting: int | None = None
    grouping: str | None = None

    def to_json(self) -> dict:
        """The result as the scorecard files it, optional members only when set."""
        out = {"n": self.n, "rungs": self.rungs, "share": self.share}
        for name in ("per_layer", "n_acting", "grouping"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    def with_rungs(self, rungs: dict, **changes) -> LadderResult:
        """This result with ``rungs`` added to its own, and ``changes`` made."""
        return replace(self, rungs={**self.rungs, **rungs}, **changes)


def _head_rungs(data: LadderInput, rungs: dict, oof: dict, bootstrap: int):
    """``(rungs, share)``: rung 3's score added, and the shares where any is defined."""
    rungs = {**rungs, Rung.HEAD: {HEAD_SCORE: item_score(data.kind, data.y, data.rung3,
                                                       data.weight)}}
    shares = _shares(data, rungs, oof, bootstrap)
    return rungs, (shares if any(v is not None for v in shares.values()) else None)


def run_ladder(data: LadderInput, *, rungs=PROBED_RUNGS,
               mlp_options: MlpOptions = MlpOptions(),
               bootstrap: int = BOOTSTRAP_RESAMPLES) -> LadderResult:
    """Every probed rung's two scores, rung 3's, and each probe type's share.

    The share pairs rung 0 and rung 1 of the **same** probe type with rung 3;
    the two probe types are never mixed in one computation.
    """
    fitter = _Fitter(data, mlp_options)
    oof = {rung: fitter.predictions(data.features[rung])
           for rung in rungs if rung in data.features}
    scored = {rung: fitter.scores(predictions) for rung, predictions in oof.items()}
    share = None
    if data.rung3 is not None:
        scored, share = _head_rungs(data, scored, oof, bootstrap)
    return LadderResult(n=int(len(data.y)), rungs=scored, share=share,
                        per_layer=_per_layer(data, fitter) if data.layers else None)
