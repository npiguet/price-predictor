"""The card-disjoint training/validation split of ``train-encoder``,
stratified by ``play_score`` quartile (FR-018).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sealed.application.encoder_labels import WinnabilityLabelMap, WinnabilityLabels
from sealed.application.encoder_training_common import RANDOM_SEED, VALIDATION_FRACTION
from sealed.domain.encoder_model import COLOR_ORDER

# ── Training/validation split (FR-018, Decision D-4) ──────────────────────────────


def _stratification_value(lbl: WinnabilityLabels) -> float | None:
    """Return the FR-018 fallback-chain stratification value for a card.

    Order: ``play_score`` → ``draw_score`` → ``cast_lift`` →
    ``color_lift_W`` → ``color_lift_U`` → ``color_lift_B`` →
    ``color_lift_R`` → ``color_lift_G``. Returns ``None`` when every
    signed cell is empty (the card is bound for the catch-all stratum).
    ``played_rate`` is not in the chain: its shrunk value is never empty,
    so with it no card would reach the catch-all stratum.
    """
    if lbl.shrunk_play_score is not None:
        return lbl.shrunk_play_score
    if lbl.shrunk_draw_score is not None:
        return lbl.shrunk_draw_score
    if lbl.shrunk_cast_lift is not None:
        return lbl.shrunk_cast_lift
    for color in COLOR_ORDER:
        v = lbl.shrunk_color_lift[color]
        if v is not None:
            return v
    return None


@dataclass(frozen=True)
class CardSplit:
    """The card-disjoint train and validation name lists, each sorted."""

    training: list[str]
    validation: list[str]


@dataclass(frozen=True)
class _Strata:
    """The labelled card names, sorted, and each one's stratum id: its
    ``play_score`` quartile bin, or -1 for the catch-all stratum.
    """

    names: list[str]
    bins: np.ndarray

    def unique_bins(self) -> list[int]:
        """Every distinct stratum id, sorted: the deterministic order the
        strata are shuffled in, so the same ``seed`` always shuffles the
        same buckets.
        """
        return sorted(set(int(b) for b in self.bins.tolist()))


def _stratify(labels: WinnabilityLabelMap) -> _Strata:
    """Bin the cards by quartile of their FR-018 stratification value."""
    names = sorted(labels.keys())
    # Use NaN as the sentinel for "card has no signed-cell signal" — a
    # plain ``or`` on the FR-018 fallback value misroutes 0.0 (a neutral
    # score) into the catch-all stratum.
    strat_raw: list[float] = []
    for n in names:
        v = _stratification_value(labels[n])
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


def _deal_strata(
    strata: _Strata, validation_fraction: float, seed: int,
) -> tuple[list[str], list[str]]:
    """Shuffle each stratum and send its ``validation_fraction`` share to validation."""
    rng = np.random.default_rng(seed)
    training: list[str] = []
    validation: list[str] = []
    for b in strata.unique_bins():
        bucket_idxs = np.where(strata.bins == b)[0]
        rng.shuffle(bucket_idxs)
        n_validation = int(round(len(bucket_idxs) * validation_fraction))
        validation_set = set(bucket_idxs[:n_validation].tolist())
        for idx in bucket_idxs:
            (validation if idx in validation_set else training).append(strata.names[idx])
    return training, validation


def _take_validation_quota(
    strata: _Strata, training: list[str], validation_fraction: float,
) -> tuple[list[str], set[str]]:
    """Small-corpus safety: take the population's expected total validation quota
    (``round(N * validation_fraction)``, at least 1) out of ``training``, from the
    largest stratum first so the kept-back cards remain proportional to
    stratum size. Returns the remaining training names and the moved ones.
    """
    target = max(1, int(round(len(strata.names) * validation_fraction)))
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


def _split_cards(
    labels: WinnabilityLabelMap,
    validation_fraction: float = VALIDATION_FRACTION,
    seed: int = RANDOM_SEED,
) -> tuple[list[str], list[str]]:
    """Card-level disjoint split, stratified by ``play_score`` quartile
    with the FR-018 fallback chain for cards whose ``play_score`` cell
    is empty. Cards with no non-empty signed-label cell go into a single
    catch-all stratum.
    """
    if not labels:
        return [], []
    strata = _stratify(labels)
    training, validation = _deal_strata(strata, validation_fraction, seed)
    # If per-stratum rounding zeroed out the validation set entirely, move the
    # validation quota from training to validation.
    if not validation and len(training) > 1:
        training, moved = _take_validation_quota(strata, training, validation_fraction)
        validation.extend(moved)
    training.sort()
    validation.sort()
    return training, validation
