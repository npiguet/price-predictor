"""The effect-record collection flags every collecting supervisor carries,
added to one command's parser."""

from __future__ import annotations

import argparse
from typing import Literal

from price_predictor.infrastructure.cli_helpers import non_negative_int, positive_int
from sealed.domain.collection_settings import CollectionCaps
from sealed.infrastructure.collection_flags._directed_forks import (
    add_directed_fork_probabilities_flag,
)

#: What a command does with ``--directed-fork-rules`` (FR-012): ``label``
#: stamps the rules on every record and forks nothing (``collect-coverage``);
#: ``aimed`` forks for them and stamps them (``collect-altered-cards``);
#: ``probabilities`` forks for them, stamps nothing and reads each rule's
#: probability from ``--directed-fork-probabilities`` (``match-outcomes``).
DirectedForks = Literal["label", "aimed", "probabilities"]

#: The namespace attribute the parser records its :data:`DirectedForks` in.
DIRECTED_FORKS_DEST = "directed_forks"

_DEFAULTS = CollectionCaps()


def add_collection_flags(
    parser: argparse.ArgumentParser, *, directed_forks: DirectedForks,
) -> None:
    """Add the cap flags and the directed-fork flags ``directed_forks`` names
    to ``parser``, and record which (read back by ``collection_caps``)."""
    if directed_forks == "label":
        _add_rule_label_flag(parser)
    _add_sampling_flags(parser)
    _add_fork_budget_flags(parser)
    _add_random_player_flags(parser)
    _add_record_flags(parser)
    if directed_forks != "label":
        _add_directed_fork_flags(parser)
    if directed_forks == "probabilities":
        add_directed_fork_probabilities_flag(parser)
    parser.set_defaults(**{DIRECTED_FORKS_DEST: directed_forks})


def _add_rule_label_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--directed-fork-rules", type=_rule_list, default=(),
        help=(
            "Comma-separated rule ids written to every record's aimed_at "
            "(FR-009a, FR-012); a label only: this command runs no directed fork"
        ),
    )


def _probe_keyword_list(text: str) -> str:
    """``--probe-keywords``: each keyword spelled as the JVM compares it
    (``KeywordEdit.normalize``: lower case, spaces as ``_``), blanks dropped.

    The worker matches the list exactly against a Forge keyword so spelled, so
    ``Trample`` or ``first strike`` would never be probed and nothing would
    say so; a keyword gate 2 does not check is refused.
    """
    known = _DEFAULTS.probe_keywords.split(",")
    named = [
        word.strip().lower().replace(" ", "_") for word in text.split(",") if word.strip()
    ]
    unknown = [word for word in named if word not in known]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"not a damage-step keyword: {', '.join(unknown)} (known: {', '.join(known)})"
        )
    return ",".join(named)


def _rule_list(text: str) -> tuple[str, ...]:
    """``--directed-fork-rules``: comma-separated rule ids, blanks dropped, so
    an empty value names no rule."""
    return tuple(rule.strip() for rule in text.split(",") if rule.strip())


def _add_sampling_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mana-cap", type=non_negative_int, default=_DEFAULTS.mana_cap,
        help=(
            "Records per unique mana ability and mana produced, per game "
            "(default: %(default)s): repeat taps observe a board that barely moved"
        ),
    )
    parser.add_argument(
        "--playability-rate", type=float, default=_DEFAULTS.playability_rate,
        help=(
            "Stage 1 of decision sampling: the share of decision candidates "
            "evaluated (default: %(default)s); legality records are coalesced "
            "instead"
        ),
    )
    parser.add_argument(
        "--zone-candidate-rate", type=float, default=_DEFAULTS.zone_candidate_rate,
        help=(
            "Share of decision candidates failing only zone (and cost or "
            "timing) written, both sampling stages together (default: "
            "%(default)s); at most --playability-rate"
        ),
    )
    parser.add_argument(
        "--plain-candidate-rate", type=float, default=_DEFAULTS.plain_candidate_rate,
        help=(
            "Share of plain decision candidates (usual zone, failing at most "
            "cost or timing) written, both sampling stages together (default: "
            "%(default)s); at most --playability-rate"
        ),
    )


def _add_fork_budget_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--interventions-per-game", type=non_negative_int,
        default=_DEFAULTS.interventions_per_game,
        help="Interventional resolutions per game (default: %(default)s)",
    )
    parser.add_argument(
        "--probes-per-game", type=non_negative_int, default=_DEFAULTS.probes_per_game,
        help=(
            "Damage-step probe forks per game (default: %(default)s); a budget "
            "spent only on keywords --probe-keywords names"
        ),
    )
    parser.add_argument(
        "--probe-keywords", type=_probe_keyword_list, default=_DEFAULTS.probe_keywords,
        help=(
            "Comma-separated damage-step keywords to probe (default: all "
            "eight); an empty string takes no probe fork at all"
        ),
    )


def _add_random_player_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--random-player-share", type=float, default=_DEFAULTS.random_player_share,
        help=(
            "Share of matches where one player is the random player, which "
            "chooses at random among the legal options at some decisions, "
            "casting cards the Forge AI never would (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--random-player-probability", type=float, default=None,
        help=(
            "P, the chance the random player chooses at random among the legal "
            "options at a decision, instead of as the Forge AI would; required "
            "when --random-player-share is above 0"
        ),
    )


def _add_record_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-records-per-game", type=positive_int, default=_DEFAULTS.max_records_per_game,
        help=(
            "Records one game may write, its forks' included (default: "
            "%(default)s); past it the worker withholds the rest, counts them "
            "and prints one line naming the game, the turn and the acting card "
            "most of them shared"
        ),
    )
    parser.add_argument(
        "--count-dropped-events", action="store_true",
        default=CollectionCaps().count_dropped_events,
        help=(
            "Count the events that reach no record, by event type and engine "
            "phase, and print the table summed over every worker when the "
            "run ends"
        ),
    )


def _add_directed_fork_flags(parser: argparse.ArgumentParser) -> None:
    """The directed-fork flags of ``match-outcomes`` and ``collect-altered-cards``
    (FR-012)."""
    parser.add_argument(
        "--directed-fork-rules", type=_rule_list, default=CollectionCaps().directed_fork_rules,
        help=(
            "Comma-separated rule ids to take directed forks for, each with a "
            "board precondition in forge-connector; the order breaks a tie "
            "between rules matching one boundary (default: none)"
        ),
    )
    parser.add_argument(
        "--directed-forks-per-game", type=non_negative_int,
        default=_DEFAULTS.directed_forks_per_game,
        help=(
            "Directed forks per game, kept or discarded, a budget beside the "
            "other forks' (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--directed-fork-probability", type=float,
        default=_DEFAULTS.directed_fork_probability,
        help=(
            "Chance a phase boundary where an enabled rule's precondition holds "
            "forks, in (0, 1] (default: %(default)s)"
        ),
    )
