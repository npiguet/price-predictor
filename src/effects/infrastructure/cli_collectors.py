"""The two collectors, ``collect-coverage`` and ``collect-altered-cards``: their
parsers, the caps and config they share, and the refusals each checks before
any worker starts.
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from effects.application.collect_altered_cards import CollectAlteredCardsConfig
from effects.application.collect_coverage import CollectCoverageConfig
from effects.application.collector_common import (
    CollectionFlags,
    collection_target,
)
from effects.domain.collection_caps import CollectionCaps
from effects.domain.shard_generation import UnacceptedGenerationError
from effects.infrastructure.cli_common import (
    _LAYOUT_REFUSED,
    _add_cards_folder,
    _add_effect_records,
    _add_holdout_flags,
    _add_holdout_sources,
    _Config,
    _optional_path,
    add_config_flags,
    config_from_args,
    exits_with,
    holdout_rule,
)
from price_predictor.domain.worker_status import WorkerEngineRefused
from price_predictor.infrastructure.forge_worker_pool import WorkerStartError
from sealed.infrastructure.collection_flags import add_collection_flags, collection_caps


def _collect_coverage_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "collect-coverage",
        help=(
            "Play weighted decks over the whole converted corpus until every "
            "card is satisfied or retired"
        ),
    )
    parser.set_defaults(func=run_collect_coverage)
    _add_effect_records(parser, required=False, help_text=(
        "Destination shard directory, a records run; this or --training-corpus "
        "names it. Unlike on match-outcomes, collection is the point of this command"
    ))
    _add_cards_folder(parser)
    _add_holdout_sources(parser)
    parser.add_argument(
        "--only-cards", type=_optional_path, default=None,
        help=(
            "The held-out coverage round over the list 'holdout-cards' writes: "
            "decks from these cards alone, counted per held-out text. Refused "
            "beside any other holdout source"
        ),
    )
    # The held-out round credits a game to a held-out text under this rule,
    # so it has to be the one build-corpus is given.
    _add_holdout_flags(parser)
    add_config_flags(parser, CollectCoverageConfig, only=(
        "wording_cards", "min_text_games", "target_records", "no_progress_rounds",
        "decks_per_round", "workers", "stop_timeout", "recycle_seconds", "seed",
        "allow_degraded", "forge_cards_path", "forge_editions_path",
    ))
    parser.add_argument(
        "--count-from", type=Path, action="append", default=None, metavar="DIR",
        help=(
            "An earlier run's records directory whose coverage counts toward "
            "satisfaction; read once at the start and never written. "
            "Repeatable; refused when it overlaps --effect-records or another"
        ),
    )
    add_collection_flags(parser, directed_forks="label")


def _collect_altered_cards_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "collect-altered-cards",
        help=(
            "Perturb Forge card scripts by one parameter and play the results, "
            "so the corpus contains texts no real card prints"
        ),
    )
    parser.set_defaults(func=run_collect_altered_cards)
    _add_effect_records(
        parser, required=False,
        help_text="Destination shard directory, a records run; this or --training-corpus names it",
    )
    add_config_flags(parser, CollectAlteredCardsConfig, only=(
        "forge_cards_path", "forge_editions_path", "altered_card_scripts", "round",
        "altered_card_games",
        "no_progress_rounds", "rule_counts", "steer_floor", "steer_altered_cards",
        "steer_min_gain", "steer_iterations", "seed",
    ))
    _add_holdout_sources(parser, excluded="held-out cards, and their altered cards,")
    # An altered card printing a held-out text is dropped under this rule, so it has
    # to be the one build-corpus is given.
    _add_cards_folder(parser)
    _add_holdout_flags(parser)
    add_config_flags(parser, CollectAlteredCardsConfig, only=(
        "decks_per_round", "workers", "stop_timeout", "recycle_seconds",
        "allow_degraded",
    ))
    parser.add_argument(
        "--continues", action="append", default=None, metavar="RUN_ID",
        help=(
            "The run id of an interrupted collect-altered-cards run into the same "
            "--effect-records (its run.json's invocations name it): its shards' "
            "games count before the first round, so no finished altered card is "
            "played again. Pass the same --seed. Repeatable; untargeted round only"
        ),
    )
    # Directed forks run here as on match-outcomes, their check included; the
    # rules also aim every record.
    add_collection_flags(parser, directed_forks="aimed")


def collector_config(
    config_type: type[_Config], args: argparse.Namespace, *,
    caps: CollectionCaps | None = None, **overrides: Any,
) -> _Config:
    """A collector's config, with its corpus location, deck holdout, holdout
    rule and caps resolved (``caps`` when the caller already checked the
    flags, else ``collection_caps`` over them); raises ValueError on a
    contradictory holdout or caps the collection flags refuse, before any
    worker starts."""
    effect_records, deck_holdout = collection_target(CollectionFlags(
        effect_records=args.effect_records,
        exclude_cards=args.exclude_cards,
        split_from=args.split_from,
        training_corpus=args.training_corpus,
        only_cards=getattr(args, "only_cards", None),
    ))
    return config_from_args(
        config_type, args,
        effect_records=effect_records, deck_holdout=deck_holdout,
        caps=caps if caps is not None else collection_caps(args), holdout=holdout_rule(args),
        **overrides,
    )


class CollectorRefusal(ValueError):
    """A collector's flags contradict each other: refused, naming the command,
    before any worker starts."""


def holdout_source_error(args: argparse.Namespace) -> str | None:
    """Why a collector cannot run without a holdout source, or None (FR-058g).

    Without ``--exclude-cards``, ``--split-from`` or ``--training-corpus`` a
    coverage round decks the held-out cards and an altered-card round varies them,
    so their texts reach training. The held-out round (``--only-cards``) decks
    them on purpose and needs none.
    """
    if getattr(args, "only_cards", None) is not None:
        return None
    if any(
        getattr(args, name, None) is not None
        for name in ("exclude_cards", "split_from", "training_corpus")
    ):
        return None
    return (
        "no holdout source: pass --exclude-cards, --split-from or "
        "--training-corpus, or this run decks the held-out cards and their "
        "texts reach training"
    )


def steered_round_error(args: argparse.Namespace) -> str | None:
    """Why a steered altered-card round cannot start, or None (FR-058g).

    It aims at the pairs the counts of the corpus being collected show short,
    so it needs ``--rule-counts``, written by ``rule-counts`` over gen-3 records.
    """
    from effects.domain.altered_card_rounds import AlteredCardRound

    if getattr(args, "round", None) is not AlteredCardRound.STEERED:
        return None
    if args.rule_counts is None:
        return "--round steered needs --rule-counts, the corpus's own gen-3 counts"
    try:
        document = json.loads(Path(args.rule_counts).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"--rule-counts {args.rule_counts}: {exc}"
    generation = document.get("generation")
    if generation is None:
        return (
            f"--rule-counts {args.rule_counts} names no generation; rerun "
            "rule-counts over the corpus being collected"
        )
    if generation != "gen-3":
        return (
            f"--rule-counts {args.rule_counts} counts {generation} records; the "
            "steered round needs the gen-3 counts of the corpus being collected"
        )
    return None


def continues_error(config: Any) -> str | None:
    """Why ``collect-altered-cards --continues`` cannot resume, or None.

    Only the untargeted round resumes: a steered run's iterations aim at the
    counts of the corpus as it stands, so it starts again from fresh
    ``rule-counts``. A run id naming no shard under ``--effect-records`` is a
    typo or another directory, and would resume nothing.
    """
    from effects.domain.altered_card_rounds import AlteredCardRound
    from effects.infrastructure.shard_io import iter_shards
    from price_predictor.infrastructure.run_manifest import refused_run_ids

    continues = getattr(config, "continues", ())
    if not continues:
        return None
    if config.round is AlteredCardRound.STEERED:
        return (
            "--continues resumes the untargeted round only; rerun rule-counts "
            "and start a new steered run"
        )
    names = [shard.name for shard in iter_shards(config.effect_records)]
    refused = refused_run_ids(config.effect_records)
    for run_id in continues:
        if not any(name.startswith(f"{run_id}.") for name in names):
            return f"--continues {run_id}: no shard of that run under {config.effect_records}"
        if run_id in refused:
            return (f"--continues {run_id}: that run stopped for its workers' engine "
                    f"({refused[run_id]}); its shards are not resumed")
    return None


def _checked_caps(command: str, args: argparse.Namespace) -> CollectionCaps:
    """The run's caps, once its flags passed every check that needs no
    config: the collection flags' own (``collection_caps``, whether each rule
    to fork for can fork among them, FR-014), then the holdout source and the
    steered round."""
    try:
        caps = collection_caps(args)
    except ValueError as exc:
        raise CollectorRefusal(f"{command}: {exc}") from exc
    error = holdout_source_error(args) or steered_round_error(args)
    if error is not None:
        raise CollectorRefusal(f"{command}: {error}")
    return caps


def _check_workers_can_start(command: str, config: Any) -> None:
    """The connector JAR, ``java`` and the list files the run reads, checked
    before any worker starts, so a missing one exits 1 naming it
    rather than in a traceback."""
    import price_predictor.infrastructure.forge_classpath as forge_classpath

    holdout = config.deck_holdout
    try:
        forge_classpath.check_worker_prerequisites(files={
            "--exclude-cards": holdout.exclude_cards, "--only-cards": holdout.only_cards,
            "--split-from": holdout.split_from,
            "--wording-cards": getattr(config, "wording_cards", None),
        })
    except FileNotFoundError as exc:
        raise CollectorRefusal(f"{command}: {exc}") from exc


def _check_conversion(command: str, config: Any) -> None:
    """The conversion the ``--cards-folder`` trees come from, checked against
    the connector JAR before any worker starts and kept in the run's
    ``run.json`` with the JAR's collection version: a tree naming no
    conversion, scripts on disk other than the ones it converted, or a
    records directory already recording another conversion or collection
    version, exits 1 naming both."""
    from price_predictor.domain.converted_provenance import ConversionRefused
    from price_predictor.infrastructure.records_conversion import record_collection

    try:
        record_collection(config.effect_records, config.source_trees.conversion())
    except ConversionRefused as exc:
        raise CollectorRefusal(f"{command}: {exc}") from exc


def _collector_runner(command: str, config_type: type, module: str) -> Callable:
    """The ``run_*`` of one collector: its config, refused as a message on a
    bad flag combination, then ``module.run`` over it.

    ``module`` is imported when the command runs, as every other ``run_*``
    imports its application module, so ``--help`` never pays for it. A
    ValueError out of the collection itself is not a refusal and keeps its
    traceback; a record of an older generation met counting the shards
    already there is a refusal, as every reader's, and so is a run stopped
    for its workers' engine (``WorkerEngineRefused``).
    """

    @exits_with({
        CollectorRefusal: 1, _LAYOUT_REFUSED: 1, UnacceptedGenerationError: 1,
        WorkerStartError: 1, WorkerEngineRefused: 1,
        "effects.application.steered_altered_cards.SteeredRoundStalled": 1,
    })
    def run(args: argparse.Namespace) -> int:
        caps = _checked_caps(command, args)
        try:
            config = collector_config(config_type, args, caps=caps)
        except ValueError as exc:
            raise CollectorRefusal(f"{command}: {exc}") from exc
        error = continues_error(config)
        if error is not None:
            raise CollectorRefusal(f"{command}: {error}")
        _check_workers_can_start(command, config)
        _check_conversion(command, config)
        print(caps.probe_announcement())
        return importlib.import_module(module).run(config)

    run.__name__ = run.__qualname__ = f"run_{command.replace('-', '_')}"
    return run


run_collect_coverage = _collector_runner(
    "collect-coverage", CollectCoverageConfig, "effects.application.collect_coverage",
)
run_collect_altered_cards = _collector_runner(
    "collect-altered-cards", CollectAlteredCardsConfig, "effects.application.collect_altered_cards",
)
