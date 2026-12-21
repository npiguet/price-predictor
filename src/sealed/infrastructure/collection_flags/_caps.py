"""The caps a command's parsed collection flags name, refused before any worker
starts when the flags contradict each other."""

from __future__ import annotations

import argparse
from dataclasses import fields

from price_predictor.domain.dataclass_defaults import field_default
from sealed.domain.collection_caps import (
    DEFAULT_PLAIN_CANDIDATE_RATE,
    DEFAULT_PLAYABILITY_RATE,
    DEFAULT_RANDOM_PLAYER_PROBABILITY,
    DEFAULT_RANDOM_PLAYER_SHARE,
    DEFAULT_ZONE_CANDIDATE_RATE,
    CollectionCaps,
)
from sealed.domain.directed_fork_needs import DirectedForkNeeds
from sealed.infrastructure.collection_flags._directed_forks import (
    check_directed_forks,
    read_directed_fork_needs,
)
from sealed.infrastructure.collection_flags._flags import DIRECTED_FORKS_DEST


def collection_caps(args: argparse.Namespace) -> CollectionCaps:
    """The caps a command's parsed flags name, once every check on them passed;
    a flag the command lacks takes the cap's default, which for the directed
    forks names no rule.

    On ``collect-coverage`` and ``collect-altered-cards`` every record is aimed
    (FR-009a): ``aimed_at`` lists ``--directed-fork-rules``, empty where it
    names none; ``collect-coverage`` takes no directed fork for them. On
    ``match-outcomes`` the rules' probabilities start from the
    ``--directed-fork-probabilities`` file.

    Raises ValueError, naming the flag, for a random player with no ``P``, a
    rate out of range or above the stage-1 share it is drawn from, a
    directed-fork probability outside (0, 1], a probabilities file the rules
    refuse, or a rule to fork for that cannot fork (FR-014: the rules
    catalogue under ``rules/``, then one JVM query, asked last and only when a
    rule is listed).
    """
    error = _random_player_error(args) or _candidate_rate_error(args) or _probability_error(args)
    if error is not None:
        raise ValueError(error)
    values = {spec.name: getattr(args, spec.name, field_default(spec))
              for spec in fields(CollectionCaps) if spec.name != "aimed_at"}
    if values["random_player_probability"] is None:
        # Unset until here so a share above 0 without one can be refused;
        # with the share at 0 the worker never reads it.
        values["random_player_probability"] = DEFAULT_RANDOM_PLAYER_PROBABILITY
    caps = CollectionCaps(**{**values, **_directed_values(args)})
    check_directed_forks(caps.directed_fork_rules)
    return caps


def _directed_values(args: argparse.Namespace) -> dict[str, object]:
    """The directed-fork fields, as the command's parser records it takes them."""
    rules = tuple(getattr(args, "directed_fork_rules", ()))
    taken = getattr(args, DIRECTED_FORKS_DEST, None)
    values: dict[str, object] = {"directed_fork_rules": () if taken == "label" else rules}
    if taken in ("label", "aimed"):
        values["aimed_at"] = rules
    needs = directed_fork_needs(args)
    if needs is not None:
        values["directed_rule_probabilities"] = needs.probabilities()
    return values


def directed_fork_needs(args: argparse.Namespace) -> DirectedForkNeeds | None:
    """The ``--directed-fork-probabilities`` file's needs, None without one.

    Raises ValueError naming the file, and the rule at fault where there is
    one (:func:`read_directed_fork_needs`).
    """
    path = getattr(args, "directed_fork_probabilities", None)
    if path is None:
        return None
    return read_directed_fork_needs(path, tuple(getattr(args, "directed_fork_rules", ())))


def _random_player_error(args: argparse.Namespace) -> str | None:
    """Why the random-player flags cannot run, or None when they can (FR-026).

    A share with no ``P`` is a random player whose behaviour nobody chose.
    """
    share = getattr(args, "random_player_share", DEFAULT_RANDOM_PLAYER_SHARE)
    probability = getattr(args, "random_player_probability", None)
    if not 0.0 <= share <= 1.0:
        return f"--random-player-share must be between 0 and 1, got {share}"
    if probability is not None and not 0.0 <= probability <= 1.0:
        return (
            f"--random-player-probability must be between 0 and 1, got {probability}"
        )
    if share > 0 and probability is None:
        return "--random-player-share above 0 needs --random-player-probability"
    return None


def _rate_range_error(rates: dict[str, float]) -> str | None:
    for flag, rate in rates.items():
        if not 0.0 <= rate <= 1.0:
            return f"{flag} must be between 0 and 1, got {rate}"
    return None


def _bucket_error(rates: dict[str, float]) -> str | None:
    stage_one = rates["--playability-rate"]
    for flag in ("--zone-candidate-rate", "--plain-candidate-rate"):
        if rates[flag] > stage_one:
            return (
                f"{flag} {rates[flag]} exceeds --playability-rate {stage_one}: "
                "a bucket cannot keep more candidates than stage 1 evaluates"
            )
    return None


def _candidate_rate_error(args: argparse.Namespace) -> str | None:
    """Why the decision-sampling rates cannot run, or None when they can
    (FR-033b).

    A bucket's rate is a share of every candidate enumerated, both stages
    together, so it cannot exceed the stage-1 share it is drawn from.
    """
    rates = {
        "--playability-rate": getattr(args, "playability_rate", DEFAULT_PLAYABILITY_RATE),
        "--zone-candidate-rate": getattr(
            args, "zone_candidate_rate", DEFAULT_ZONE_CANDIDATE_RATE
        ),
        "--plain-candidate-rate": getattr(
            args, "plain_candidate_rate", DEFAULT_PLAIN_CANDIDATE_RATE
        ),
    }
    return _rate_range_error(rates) or _bucket_error(rates)


def _probability_error(args: argparse.Namespace) -> str | None:
    """Why ``--directed-fork-probability`` cannot run, or None."""
    probability = getattr(args, "directed_fork_probability", None)
    if probability is not None and not 0.0 < probability <= 1.0:
        return f"--directed-fork-probability must be in (0, 1], got {probability}"
    return None
