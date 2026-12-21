"""What a MatchWorkerMain worker is started with: its decks, what it records,
its stop protocol and its run, as :class:`WorkerLaunch` gathers them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path

#: Default weight of the file-sampled side-B method relative to the 4 Forge
#: methods (combined weight 10): ``WorkerDecks().side_b_weight``, which the
#: supervisor, the CLI fallback and the CLI help text read.
_DEFAULT_SIDE_B_DECKS_WEIGHT = 4


@dataclasses.dataclass(frozen=True)
class WorkerDecks:
    """Where a match worker's decks come from.

    Attributes:
        side_a: When given, the worker samples deck A from this
            generated-decks file instead of using the 4 Forge build methods on side
            A (``-Dside.a.decks.file``).
        side_b: When given, the worker rolls deck B between the 4 Forge
            build methods (weights 4:3:2:1) and sampling from this file (weight
            ``side_b_weight``); when None, deck B uses Forge build methods only
            (``-Dside.b.decks.file``).
        side_b_weight: Weight of the file-sampled side-B build method relative to
            the Forge build methods; ignored without ``side_b``
            (``-Dside.b.decks.weight``).
        decks_only: Both sides sample from the decks file instead of rolling
            the 4 Forge build methods, and no pool is opened
            (``-Dsealed.decks.only=true``): for decks that belong to no set —
            a coverage or altered-card deck drawn from the whole corpus — where
            resolving the set code would fail.
        exclude_cards: A file of card names no pool may hold
            (``-Dsealed.exclude.cards``). The worker opens its own pool per
            match rather than reading a pools file, so a depleted collection
            run needs the exclusion here; without it it would quietly play
            full-strength pools.
    """

    side_a: Path | None = None
    side_b: Path | None = None
    side_b_weight: int = _DEFAULT_SIDE_B_DECKS_WEIGHT
    decks_only: bool = False
    exclude_cards: Path | None = None


@dataclasses.dataclass(frozen=True)
class WorkerRecords:
    """What a match worker records of its games beside the match outcomes.

    Attributes:
        directory: When given, the worker also writes effect records to a
            JSONL shard in this directory (``-Deffect.records.dir``). The
            instrumentation rides matches that were going to be played anyway
            and costs no extra simulation.
        worker_index: This worker's slot, which the shard filename and every
            record id carry (``-Deffect.worker.index``). The id's other half —
            the JVM lifetime — is minted by the worker itself, because this
            process is restarted many times per run and a supervisor-supplied
            number would be one more thing a launcher could forget.
        collection_caps: Per-worker collection caps, as produced by
            ``effects.domain.collection_caps.as_system_properties``. Like
            ``worker_index``, passed only alongside ``directory``; the worker
            falls back to its own defaults for anything absent.
        allow_degraded: Whether the run goes on over an engine short of the
            effect-record hooks (``--allow-degraded``): the worker refuses to
            start on one unless it is set (``-Dworker.allow.degraded``).
        altered_card_scripts: When given, a directory of perturbed Forge scripts to
            stage into Forge's custom-cards directory before the card database
            loads (``-Deffect.altered.card.scripts``). Staging also registers every
            name with ``AlteredCardRegistry``, which is what makes an altered card's
            provenance key resolve to ``altered-card-scripts/`` rather than
            ``cardsfolder/``. Read by ``ForgeEnvironmentInitializer.initialize``
            at worker startup, so a script that only appears afterward is
            invisible for the life of the JVM.
    """

    directory: Path | None = None
    worker_index: int = 0
    collection_caps: Mapping[str, object] | None = None
    altered_card_scripts: Path | None = None
    allow_degraded: bool = False


@dataclasses.dataclass(frozen=True)
class WorkerStopProtocol:
    """A match worker's side of the stop protocol (``contracts/cli.md`` §
    Match worker stop protocol); without a stop file the worker runs until
    killed.

    Attributes:
        stop_file: The file whose existence asks the worker to stop at its
            game's end (``-Dworker.stop.file``); the supervisor creates it,
            the worker never does.
        recycle_seconds: The JVM age at which the worker stops itself at its
            next game end (``-Dworker.recycle.seconds``).
    """

    stop_file: Path | None = None
    recycle_seconds: int | None = None


@dataclasses.dataclass(frozen=True)
class WorkerLaunch:
    """Everything a MatchWorkerMain worker is started with.

    Attributes:
        output_file: Where the worker appends match outcomes; None for a
            records-only worker, which builds neither sealed writer.
        run_id: Supervisor-generated UUID stamped onto every match line
            (``-Dmatch.run.id``).
        best_of: Number of games per match (e.g. 3, 7, 17), a positive odd
            integer (``-Dmatch.best.of``).
        decks: Where its decks come from (:class:`WorkerDecks`).
        records: What it records beside the outcomes (:class:`WorkerRecords`).
        stop: Its stop file and recycle age (:class:`WorkerStopProtocol`).
        progress_file: When given, the worker appends one line per completed
            match to this file (``-Dsealed.progress.file``). Written
            unconditionally — independent of ``output_file``/records-only mode
            and of both sealed writers — because a progress tally is not a
            corpus and must not ride the gate that keeps records-only mode out
            of one. This is what lets a records-only round (``output_file`` is
            None) be bounded: without a real destination for ``output_file``,
            nothing else this worker writes grows with each completed match.
    """

    output_file: Path | None
    run_id: str
    best_of: int
    decks: WorkerDecks = dataclasses.field(default_factory=WorkerDecks)
    records: WorkerRecords = dataclasses.field(default_factory=WorkerRecords)
    stop: WorkerStopProtocol = dataclasses.field(default_factory=WorkerStopProtocol)
    progress_file: Path | None = None

    def check(self) -> None:
        """Raise ValueError for a launch the worker cannot run: ``best_of``
        not a positive odd integer, or neither an output file nor effect
        records, with which it would play matches and record nothing."""
        if self.best_of < 1 or self.best_of % 2 == 0:
            raise ValueError(
                f"best_of must be a positive odd integer, got: {self.best_of}"
            )
        if self.output_file is None and self.records.directory is None:
            raise ValueError(
                "the worker needs an output file, effect records, or both; "
                "with neither it would play matches and record nothing"
            )
