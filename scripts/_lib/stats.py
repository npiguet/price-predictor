"""Small statistics the probe scripts share.

Every function drops non-finite inputs before computing and returns NaN, never
raises, when there is too little left to compute on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats as _scipy_stats

# AUC and R² are the package's, so a probe and the control score compute one
# number one way (research E1); ``auc`` ranks with ties counted half and drops
# non-finite scores, NaN without both labels.
from effects.domain.score_scales import auc  # noqa: F401  (re-exported)
from effects.domain.score_scales import r_squared as weighted_r2


def finite_pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    """``x`` and ``y`` as float arrays, restricted to the rows finite in both."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def _degenerate(x: np.ndarray, y: np.ndarray, min_n: int) -> bool:
    return len(x) < min_n or x.std() == 0 or y.std() == 0


def pearson(x, y, min_n: int = 3) -> float:
    x, y = finite_pair(x, y)
    if _degenerate(x, y, min_n):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pearson_fisher_se(r: float, n: int) -> float:
    """Large-sample SE of a Pearson ``r``: the Fisher-z SE, delta-mapped back to r."""
    if n < 4 or not np.isfinite(r):
        return float("nan")
    return float((1 - r * r) / np.sqrt(n - 3))


def spearman(x, y, min_n: int = 3) -> float:
    """Spearman rank correlation, ties given their average rank."""
    x, y = finite_pair(x, y)
    if _degenerate(x, y, min_n):
        return float("nan")
    return float(_scipy_stats.spearmanr(x, y).statistic)


@dataclass(frozen=True)
class Resample:
    """How :func:`bootstrap_ci` resamples: the statistic (taking ``axis``), the
    number of draws, the seed and the two-sided level."""

    stat: Callable = np.mean
    n_boot: int = 4000
    seed: int = 0
    alpha: float = 0.05


def bootstrap_ci(values, resample: Resample = Resample()) -> tuple[float, float]:
    """Percentile bootstrap interval of ``resample.stat`` over the finite ``values``."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(resample.seed)
    draws = resample.stat(v[rng.integers(0, len(v), size=(resample.n_boot, len(v)))], axis=1)
    alpha = resample.alpha
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def mean_se(values) -> tuple[float, float, int]:
    """Mean, its standard error and the count, over the finite non-None ``values``."""
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan"), 0
    se = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else float("nan")
    return float(a.mean()), se, int(a.size)


@dataclass(frozen=True)
class Summary:
    """A one-sample mean with its standard error, count, and the t test of
    "the mean is zero" (for paired differences: "no effect")."""

    mean: float
    se: float
    n: int

    @classmethod
    def of(cls, values) -> Summary:
        """The :func:`mean_se` of ``values``."""
        return cls(*mean_se(values))

    @property
    def t(self) -> float:
        """``mean / se``; NaN without a positive, finite SE."""
        if self.se > 0 and np.isfinite(self.se):
            return self.mean / self.se
        return float("nan")

    @property
    def p(self) -> float:
        """The two-sided p-value of :attr:`t` on ``n - 1`` degrees of freedom."""
        t = self.t
        if self.n > 1 and np.isfinite(t):
            return float(2 * _scipy_stats.t.sf(abs(t), self.n - 1))
        return float("nan")

    def as_dict(self) -> dict:
        return {"mean": self.mean, "se": self.se, "n": self.n, "t": self.t, "p": self.p}


def pearson_n(x, y, min_n: int = 3) -> tuple[float, int]:
    """:func:`pearson` and the number of rows finite in both, which it ran on."""
    x, y = finite_pair(x, y)
    return pearson(x, y, min_n), len(x)


def spearman_brown(r_half: float) -> float:
    """Spearman-Brown: the reliability of a full-length measure from the
    correlation ``r_half`` of its two halves, ``2r / (1 + r)``."""
    if not np.isfinite(r_half) or 1.0 + r_half == 0.0:
        return float("nan")
    return 2.0 * r_half / (1.0 + r_half)


def wcorr(x, y, w=None) -> float:
    """Weighted Pearson correlation over the rows finite in ``x``, ``y`` and ``w``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 3 or w.sum() <= 0:
        return float("nan")
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cxy = np.average((x - mx) * (y - my), weights=w)
    cxx = np.average((x - mx) ** 2, weights=w)
    cyy = np.average((y - my) ** 2, weights=w)
    return float(cxy / np.sqrt(cxx * cyy)) if cxx > 0 and cyy > 0 else float("nan")


def weighted_mean(x, w) -> float:
    """The ``w``-weighted mean over the rows finite in ``x`` and ``w``; NaN with none."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(w)
    if not ok.any():
        return np.nan
    return float(np.average(x[ok], weights=w[ok]))


def weighted_var(v: np.ndarray, w: np.ndarray) -> float:
    """The ``w``-weighted variance of ``v`` about its weighted mean (no
    small-sample correction)."""
    return float(np.average((v - np.average(v, weights=w)) ** 2, weights=w))


def weighted_rms(x: np.ndarray, w: np.ndarray) -> float:
    """The ``w``-weighted root mean square of ``x`` (of residuals: their weighted SD
    about zero)."""
    return float(np.sqrt(np.average(x ** 2, weights=w)))


@dataclass(frozen=True)
class LinearFit:
    """Coefficients of a least-squares fit with their standard errors."""

    beta: np.ndarray
    se: np.ndarray
    r2: float
    n: int
    rank: int

    @property
    def t(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.beta / self.se


def wls(X, y, w=None) -> LinearFit:
    """Weighted least squares with HC0 (heteroscedasticity-robust) standard errors.

    Rows with a non-finite value or a non-positive weight are dropped. The
    sandwich's middle term weights each squared residual by ``w²``: the
    estimator is ``(X'WX)⁻¹ X'W y``, so its score contributions are ``w·r·x``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(w) & (w > 0)
    X, y, w = X[ok], y[ok], w[ok]
    bread = np.linalg.pinv(X.T @ (X * w[:, None]))
    beta = bread @ (X.T @ (w * y))
    resid = y - X @ beta
    score = X * (w * resid)[:, None]
    cov = bread @ (score.T @ score) @ bread
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return LinearFit(beta, se, weighted_r2(y, X @ beta, w), int(ok.sum()),
                     int(np.linalg.matrix_rank(X)))


def ols(X, y) -> LinearFit:
    """Ordinary least squares with classical standard errors.

    Tolerates a rank-deficient design: ``lstsq`` returns the minimum-norm
    solution and the residual degrees of freedom count the rank, not the columns.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = float(resid @ resid) / (len(y) - rank) * np.linalg.pinv(X.T @ X)
    return LinearFit(beta, np.sqrt(np.abs(np.diag(cov))),
                     1.0 - float(resid.var() / y.var()), len(y), int(rank))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """The logistic function, its argument clipped to [-60, 60] against overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def logistic_irls(X: np.ndarray, y: np.ndarray, lam: float = 1e-3,
                  iters: int = 60) -> np.ndarray:
    """Ridge-penalized logistic regression by Newton/IRLS.

    ``X`` must already carry an intercept column at index 0; the intercept is
    left unpenalized. Penalty is ``0.5 * lam * ||w[1:]||^2`` on the summed
    negative log-likelihood. Kept over sklearn's ``LogisticRegression(C=1/lam)``,
    the same objective, because a linearly separable fit (t7's deck fingerprint)
    has its optimum at very large weights, which Newton steps reach and lbfgs's
    default tolerance stops short of, moving the reported coefficients.
    """
    n, d = X.shape
    w = np.zeros(d)
    pen = np.full(d, lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (y - p) - pen * w
        wgt = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * wgt[:, None]) + np.diag(pen) + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, g)
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


@dataclass(frozen=True)
class Matching:
    """Exact-cell matching of a class against its controls: each row's
    ``cell``, whether it is in the class, and the fewest class rows and
    control rows a cell must hold to count."""

    cell: np.ndarray
    is_class: np.ndarray
    min_class: int = 1
    min_control: int = 5


def matched_deficit(matching: Matching, values, weights=None) -> tuple[float, int]:
    """Cell-weighted mean difference, class − control, over the cells holding
    at least ``min_class`` class rows and ``min_control`` controls with a
    finite value (and a positive weight); each cell counts
    ``min(n_class, n_control)``. Means are weighted by ``weights`` when given.
    Returns ``(deficit, cells used)``, NaN when no cell qualifies."""
    cell, is_class = matching.cell, matching.is_class
    usable = np.isfinite(values) if weights is None else np.isfinite(values) & (weights > 0)

    def mean(m):
        return values[m].mean() if weights is None else np.average(values[m], weights=weights[m])

    tot = tot_w = 0.0
    n_cells = 0
    for c in np.unique(cell):
        m = (cell == c) & usable
        a, b = m & is_class, m & ~is_class
        if a.sum() < matching.min_class or b.sum() < matching.min_control:
            continue
        k = min(a.sum(), b.sum())
        tot += k * (mean(a) - mean(b))
        tot_w += k
        n_cells += 1
    return (tot / tot_w if tot_w else np.nan), n_cells


def match_without_replacement(queries, pool, weights=None) -> list[tuple[int, int, float]]:
    """Greedy nearest-neighbour matching on (``weights``-scaled) L1 distance.

    Each row of ``queries`` in turn takes the closest row of ``pool`` not yet
    taken, ties in ``np.argsort``'s order; once the pool is spent, the rest
    match nothing. Returns ``(query row, pool row, distance)`` per match.
    """
    taken: set[int] = set()
    matches = []
    for qi, query in enumerate(queries):
        gap = np.abs(pool - query)
        d = (gap if weights is None else gap * weights).sum(axis=1)
        j = next((int(j) for j in np.argsort(d) if int(j) not in taken), None)
        if j is not None:
            taken.add(j)
            matches.append((qi, j, float(d[j])))
    return matches


def participation_ratio(eigenvalues) -> float:
    """``(Σλ)² / Σλ²``: how many dimensions a space effectively uses.

    ``d`` when every direction carries equal variance, 1 when one carries it
    all. Scale-free, so variance shares read the same as eigenvalues.
    """
    lam = np.clip(np.asarray(eigenvalues, dtype=np.float64), 0.0, None)
    squares = float((lam ** 2).sum())
    return float(lam.sum()) ** 2 / squares if squares > 0 else float("nan")


def covariance_eigenvalues(points) -> np.ndarray:
    """Eigenvalues of the sample covariance of a point cloud (rows are points)."""
    points = np.asarray(points, dtype=np.float64)
    centred = points - points.mean(axis=0, keepdims=True)
    return np.linalg.eigvalsh(centred.T @ centred / max(1, len(centred) - 1))


def softmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max())
    return e / e.sum()


def kl_divergence(p, q, floor: float = 0.0) -> float:
    """``KL(p‖q)`` over the support of ``p``; ``floor`` guards a zero in ``q``."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    s = p > 0
    return float(np.sum(p[s] * np.log(p[s] / np.maximum(q[s], floor))))


def js_distance(p, q) -> float:
    """Jensen-Shannon distance: the square root of the JS divergence."""
    m = 0.5 * (np.asarray(p, dtype=float) + np.asarray(q, dtype=float))
    return float(np.sqrt(max(0.0, 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m))))


def ridge_cv_r2(X, Y, cv: CrossFit, alpha: float) -> np.ndarray:
    """Out-of-fold R² of a grouped ridge fit: one per column of ``Y``, then pooled."""
    from sklearn.linear_model import Ridge

    pred = oof_predict(Ridge(alpha=alpha), X, Y, cv)
    ss_res = ((Y - pred) ** 2).sum(axis=0)
    ss_tot = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    return np.append(1 - ss_res / ss_tot, 1 - ss_res.sum() / ss_tot.sum())


@dataclass(frozen=True, eq=False)
class CrossFit:
    """How :func:`oof_predict` splits and fits: the group of each row (no group sits
    on both sides of a fit), the ``GroupKFold`` fold count, the per-row weight passed
    to every fit, and the estimator method read."""

    groups: np.ndarray
    folds: int = 5
    weight: np.ndarray | None = None
    method: str = "predict"


def oof_predict(model, X, y, cv: CrossFit) -> np.ndarray:
    """Out-of-fold predictions of ``model`` over ``cv``'s grouped folds."""
    from sklearn.model_selection import GroupKFold, cross_val_predict

    params = None if cv.weight is None else {"sample_weight": cv.weight}
    return cross_val_predict(model, X, y, groups=cv.groups, cv=GroupKFold(cv.folds),
                             method=cv.method, params=params)


def ols_cluster(X, y, clusters) -> LinearFit:
    """Ordinary least squares with cluster-robust (CR1) standard errors.

    ``X`` carries its own intercept column; ``clusters`` labels each row. The
    sandwich takes the usual ``G/(G-1) · (N-1)/(N-K)`` small-sample correction.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ (X.T @ y)
    resid = y - X @ beta
    _, cluster = np.unique(np.asarray(clusters), return_inverse=True)
    scores = np.zeros((cluster.max() + 1, k))
    np.add.at(scores, cluster, X * resid[:, None])
    g = len(scores)
    correction = g / max(g - 1, 1) * (n - 1) / max(n - k, 1)
    cov = bread @ (scores.T @ scores) @ bread * correction
    return LinearFit(beta, np.sqrt(np.clip(np.diag(cov), 0, None)),
                     weighted_r2(y, X @ beta), n, int(np.linalg.matrix_rank(X)))


def cluster_mean_se(values, clusters) -> tuple[float, float]:
    """The mean of ``values`` and its standard error clustered on ``clusters``."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    fit = ols_cluster(np.ones((len(values), 1)), values, clusters)
    return float(fit.beta[0]), float(fit.se[0])


def pairwise_correct(diff) -> np.ndarray:
    """Per pair, whether the score difference ranks the winner first: 1 when
    positive, 0 when negative, ½ for an exact tie."""
    diff = np.asarray(diff, dtype=float)
    return np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))


def coin_flip_band(n: int) -> float:
    """Two standard errors of a coin-flip accuracy over ``n`` pairs: accuracy
    differences inside it are indistinguishable from noise."""
    return 2 * (0.25 / max(n, 1)) ** 0.5
