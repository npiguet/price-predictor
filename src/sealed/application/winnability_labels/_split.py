"""The card-disjoint training/validation split of the labelled cards,
stratified by ``play_score`` quartile (FR-018).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sealed.application.winnability_labels._label_file import LABEL_NAMES

_VALIDATION_FRACTION: float = 0.2
_SEED: int = 42

# ── Training/validation split (FR-018, Decision D-4) ──────────────────────────────


#: The labels a card is stratified on, the first one it has a value for.
#: ``played_rate`` is not among them: it is never empty, so with it no card
#: would reach the catch-all stratum.
_STRATIFIED_ON = tuple(
    i for i, name in enumerate(LABEL_NAMES) if name != "played_rate")


def _stratification_value(shrunk: Sequence[float | None]) -> float | None:
    """The FR-018 fallback chain: the first of the card's signed labels that is
    not empty, ``None`` when all are (the catch-all stratum's cards)."""
    return next((shrunk[i] for i in _STRATIFIED_ON if shrunk[i] is not None), None)


@dataclass(frozen=True)
class _Strata:
    """The labelled card names, sorted, and each one's stratum id: its
    ``play_score`` quartile bin, or -1 for the catch-all stratum.
    """

    names: list[str]
    bins: np.ndarray

    def unique_bins(self) -> list[int]:
        """Every distinct stratum id, sorted: the deterministic order the
        strata are shuffled in, so every call shuffles the same buckets.
        """
        return sorted(set(int(b) for b in self.bins.tolist()))


def _stratify(shrunk: Mapping[str, Sequence[float | None]]) -> _Strata:
    """Bin the cards by quartile of their FR-018 stratification value."""
    names = sorted(shrunk)
    # Use NaN as the sentinel for "card has no signed-cell signal" — a
    # plain ``or`` on the FR-018 fallback value misroutes 0.0 (a neutral
    # score) into the catch-all stratum.
    strat_raw: list[float] = []
    for n in names:
        v = _stratification_value(shrunk[n])
        strat_raw.append(float("nan") if v is None else v)
    strat_values = np.array(strat_raw, dtype=np.float64)
    catch_all_mask = np.isnan(strat_values)

    # Quartile-stratify the cards whose signed-cell value is non-NaN.
    bin_assignments = np.full(len(names), -1, dtype=np.int64)
    if not catch_all_mask.all():
        finite = strat_values[~catch_all_mask]
        edges = np.unique(np.quantile(finite, [0.25, 0.5, 0.75]))
        bin_assignments[~catch_all_mask] = np.digitize(finite, edges)
    return _Strata(names, bin_assignments)


def _deal_strata(strata: _Strata) -> tuple[list[str], list[str]]:
    """Shuffle each stratum and send its ``_VALIDATION_FRACTION`` to validation."""
    rng = np.random.default_rng(_SEED)
    training: list[str] = []
    validation: list[str] = []
    for b in strata.unique_bins():
        bucket_idxs = np.where(strata.bins == b)[0]
        rng.shuffle(bucket_idxs)
        n_validation = int(round(len(bucket_idxs) * _VALIDATION_FRACTION))
        validation_set = set(bucket_idxs[:n_validation].tolist())
        for idx in bucket_idxs:
            (validation if idx in validation_set else training).append(strata.names[idx])
    return training, validation


def _take_validation_quota(
    strata: _Strata, training: list[str],
) -> tuple[list[str], set[str]]:
    """Small-corpus safety: take the population's expected total validation quota
    (``round(N * _VALIDATION_FRACTION)``, at least 1) out of ``training``, from the
    largest stratum first so the kept-back cards remain proportional to
    stratum size. Returns the remaining training names and the moved ones.
    """
    target = max(1, int(round(len(strata.names) * _VALIDATION_FRACTION)))
    # Sort train by stratum size descending so we steal from the
    # bigger buckets first. A name → bucket-id dict keeps this linear
    # (the earlier ``names.index(n)`` form was O(n²)).
    names, bins = strata.names, strata.bins
    name_to_bucket = {names[i]: int(bins[i]) for i in range(len(names))}
    bucket_sizes = {b: int((bins == b).sum()) for b in strata.unique_bins()}
    train_with_bucket = sorted(
        training, key=lambda n: (-bucket_sizes[name_to_bucket[n]], n),
    )
    moved = set(train_with_bucket[:target])
    return [n for n in training if n not in moved], moved


def split_cards(
    shrunk: Mapping[str, Sequence[float | None]],
) -> tuple[list[str], list[str]]:
    """The training and the validation cards, each sorted: a fifth of the cards
    is held out, the same ones at every call.

    ``shrunk`` maps each card to its shrunk labels, in the order of
    ``LABEL_NAMES``. The split is stratified by ``play_score`` quartile, by the
    first other signed label for a card with no ``play_score``; the cards with
    none are a stratum of their own.
    """
    if not shrunk:
        return [], []
    strata = _stratify(shrunk)
    training, validation = _deal_strata(strata)
    # If per-stratum rounding zeroed out the validation set entirely, move the
    # validation quota from training to validation.
    if not validation and len(training) > 1:
        training, moved = _take_validation_quota(strata, training)
        validation.extend(moved)
    training.sort()
    validation.sort()
    return training, validation
