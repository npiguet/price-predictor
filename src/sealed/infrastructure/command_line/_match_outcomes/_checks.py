"""The flag checks of ``match-outcomes``, and the conversion a collection's
records join against.

An effect record names its abilities by provenance keys that join against a
converted tree's sidecars, so a collection names that tree, ``--cards-folder``,
and refuses to start when the card scripts its workers read are not the ones
the tree's conversion converted, or the connector JAR names no collection
version (``price_predictor.infrastructure.converted_provenance``). A plain
``match-outcomes`` run writes no keyed record, so it names no tree and
nothing is checked.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sealed.domain.collection_settings import CollectionCaps
from sealed.infrastructure.collection_flags import collection_caps
from sealed.infrastructure.command_line._match_outcomes._flags import outcomes_dir


def outcomes_dir_error(args: argparse.Namespace) -> str | None:
    """Why ``match-outcomes`` has nowhere to append its corpora, or None."""
    if outcomes_dir(args) is None:
        return "--outcomes-dir or --effect-records is required: no default directory"
    return None


def cards_folder_error(args: argparse.Namespace) -> str | None:
    """Why ``--cards-folder`` and ``--effect-records`` cannot run as given, or None."""
    collecting = bool(getattr(args, "effect_records", None))
    named = getattr(args, "cards_folder", None) is not None
    if collecting and not named:
        return (
            "--effect-records needs --cards-folder: the converted tree the records'"
            " provenance keys join against, whose conversion is checked against the"
            " card scripts the workers read"
        )
    if named and not collecting:
        return (
            "--cards-folder needs --effect-records: without it no record is keyed,"
            " so nothing joins against a conversion"
        )
    return None


def worker_stop_error(args: argparse.Namespace) -> str | None:
    """Why the stop flags cannot apply, or None: a worker prints its stop
    line to the log only a run collecting effect records keeps."""
    given = [
        flag for flag, dest in (("--stop-timeout", "stop_timeout"),
                                ("--recycle-seconds", "recycle_seconds"))
        if getattr(args, dest, None) is not None
    ]
    if given and not getattr(args, "effect_records", None):
        return (
            f"{' and '.join(given)} need --effect-records: without it the workers "
            "keep no log, and the worker pool recycles and ends them by the kill"
        )
    return None


def allow_degraded_error(args: argparse.Namespace) -> str | None:
    """Why ``--allow-degraded`` cannot apply, or None: only a run collecting
    effect records keeps the worker logs whose engine it judges."""
    if getattr(args, "allow_degraded", False) and not getattr(args, "effect_records", None):
        return (
            "--allow-degraded needs --effect-records: without it nothing judges "
            "the workers' engine"
        )
    return None


def random_player_records_error(args: argparse.Namespace) -> str | None:
    """Why the random player cannot run here, or None (FR-026): beyond the
    collectors' shared rules, a random-player match writes effect records only,
    so one with nowhere to write them plays for nothing."""
    if getattr(args, "random_player_share", 0.0) > 0 and not getattr(args, "effect_records", None):
        return (
            "--random-player-share above 0 needs --effect-records: a random-player"
            " match writes effect records only"
        )
    return None


def _first_error(args: argparse.Namespace, checks) -> None:
    """Raise ValueError with the first of ``checks``' refusals, if any."""
    for check in checks:
        error = check(args)
        if error is not None:
            raise ValueError(error)


def checked_collection_caps(args: argparse.Namespace) -> CollectionCaps:
    """The run's collection caps, once every flag check passed; raises
    ValueError with the first refusal: where the corpora go, the converted
    tree, the collection flags' own checks (``collection_caps``, whether each
    listed directed rule can fork among them, FR-014), the random player's
    records, the stop flags, then ``--allow-degraded``."""
    _first_error(args, (outcomes_dir_error, cards_folder_error))
    caps = collection_caps(args)
    _first_error(args, (random_player_records_error, worker_stop_error, allow_degraded_error))
    return caps


def check_conversion(args: argparse.Namespace, effect_records_dir: Path | None) -> None:
    """Refuse a collection whose ``--cards-folder`` names no conversion, or one
    of other card scripts than the workers read, or into a records directory
    already recording another conversion or collection version
    (``ConversionRefused``); keep the conversion and the connector's
    collection version in the run's ``run.json``.
    Nothing for a run collecting no effect records."""
    if effect_records_dir is None:
        return
    from price_predictor.infrastructure.converted_provenance import collection_conversion
    from price_predictor.infrastructure.records_conversion import record_collection

    record_collection(effect_records_dir, collection_conversion([Path(args.cards_folder)]))
