"""A MatchWorkerMain worker: what it is started with, as :class:`WorkerLaunch`
gathers it, and the Java subprocess :meth:`WorkerLaunch.start` spawns from it."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path
from typing import IO

from price_predictor.infrastructure import forge_classpath, jvm_processes
from price_predictor.infrastructure.worker_stops import graceful_popen_options
from sealed.domain.collection_settings import CollectionCaps
from sealed.infrastructure.forge_workers._properties import system_properties

#: The worker's ``-Xmx``. 1200m is containment, not a memory budget. Forge
#: misbehaves late in a JVM's life — runaway allocation, loops that do not
#: terminate — and a small heap turns that into an early, cheap death that
#: ForgeWorkerPool restarts, instead of one worker dragging the machine down
#: hours into a run. The price is a handful of GC crashes per overnight run,
#: which is accepted: a crashed worker costs the game it was playing (cut, no
#: game-end marker) and nothing else. Raising it hides the pathology rather
#: than containing it, and it is paired with the pool's recycle
#: (ForgeWorkerPool._kill_oldest_worker, and with a stop file
#: recycle_seconds) — the two are one measure, not two knobs.
WORKER_XMX = "1200m"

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
class WorkerLaunch:
    """Everything a MatchWorkerMain worker is started with; :meth:`start`
    spawns it.

    Attributes:
        output_file: Where the worker appends match outcomes; None for a
            records-only worker, which builds neither sealed writer.
        run_id: Supervisor-generated UUID stamped onto every match line
            (``-Dmatch.run.id``).
        best_of: Number of games per match (e.g. 3, 7, 17), a positive odd
            integer (``-Dmatch.best.of``).
        decks: Where its decks come from (:class:`WorkerDecks`).
        progress_file: When given, the worker appends one line per completed
            match to this file (``-Dsealed.progress.file``). Written
            unconditionally — independent of ``output_file``/records-only mode
            and of both sealed writers — because a progress tally is not a
            corpus and must not ride the gate that keeps records-only mode out
            of one. This is what lets a records-only round (``output_file`` is
            None) be bounded: without a real destination for ``output_file``,
            nothing else this worker writes grows with each completed match.
        records_dir: When given, the worker also writes effect records to a
            JSONL shard in this directory (``-Deffect.records.dir``). The
            instrumentation rides matches that were going to be played anyway
            and costs no extra simulation.
        worker_index: This worker's slot, which the shard filename and every
            record id carry (``-Deffect.worker.index``). The id's other half —
            the JVM lifetime — is minted by the worker itself, because this
            process is restarted many times per run and a supervisor-supplied
            number would be one more thing a launcher could forget. Passed
            only alongside ``records_dir``.
        collection_caps: What the worker may collect per game. Like
            ``worker_index``, passed only alongside ``records_dir``; without
            them the worker keeps its own defaults.
        altered_card_scripts: When given, a directory of perturbed Forge scripts to
            stage into Forge's custom-cards directory before the card database
            loads (``-Deffect.altered.card.scripts``). Staging also registers every
            name with ``AlteredCardRegistry``, which is what makes an altered card's
            provenance key resolve to ``altered-card-scripts/`` rather than
            ``cardsfolder/``. Read by ``ForgeEnvironmentInitializer.initialize``
            at worker startup, so a script that only appears afterward is
            invisible for the life of the JVM.
        allow_degraded: Whether the run goes on over an engine short of the
            effect-record hooks (``--allow-degraded``): the worker refuses to
            start on one unless it is set (``-Dworker.allow.degraded``).
            Passed only alongside ``records_dir``.
        stop_file: The worker's side of the stop protocol (``contracts/cli.md``
            § Match worker stop protocol): the file whose existence asks the
            worker to stop at its game's end (``-Dworker.stop.file``); the
            supervisor creates it, the worker never does. Without one the
            worker runs until killed.
        recycle_seconds: The JVM age at which the worker stops itself at its
            next game end (``-Dworker.recycle.seconds``).
    """

    output_file: Path | None
    run_id: str
    best_of: int
    decks: WorkerDecks = dataclasses.field(default_factory=WorkerDecks)
    progress_file: Path | None = None
    records_dir: Path | None = None
    worker_index: int = 0
    collection_caps: CollectionCaps | None = None
    altered_card_scripts: Path | None = None
    allow_degraded: bool = False
    stop_file: Path | None = None
    recycle_seconds: int | None = None

    def start(self, *, log_file: IO[bytes] | None = None) -> subprocess.Popen:
        """Spawn the MatchWorkerMain Java subprocess this launch describes
        and return its Popen handle, which the supervisor waits on and
        terminates. ``log_file``: an open binary file for the worker's stdout
        and stderr; None discards them.

        The Forge classpath and the JVM command come from
        ``price_predictor.infrastructure``'s ``forge_classpath`` and
        ``jvm_processes``, looked up on those modules at each start (a test
        patches them there).

        A worker under the stop protocol (a stop file) runs in a process
        group of its own, so the console's Ctrl-C reaches the supervisor
        alone, which asks it to stop at its game's end; one without keeps
        the console's signal.

        Raises:
            ValueError: For a launch the worker cannot run: ``best_of`` not a
                positive odd integer, or neither an output file nor effect
                records, with which it would play matches and record nothing.
            FileNotFoundError: If the JAR is not found or java is not on PATH.
        """
        self._check()
        cmd = jvm_processes.build_jvm_command(
            main_class="com.pricepredictor.connector.MatchWorkerMain",
            classpath=forge_classpath.build_forge_classpath(),
            options=jvm_processes.JvmOptions(
                system_properties=system_properties(self), xmx=WORKER_XMX,
            ),
        )
        stdio = log_file if log_file is not None else subprocess.DEVNULL
        group = (graceful_popen_options() if self.stop_file is not None
                 else {"start_new_session": True})
        return subprocess.Popen(cmd, stdout=stdio, stderr=stdio, **group)

    def _check(self) -> None:
        """Raise ValueError for a launch the worker cannot run."""
        if self.best_of < 1 or self.best_of % 2 == 0:
            raise ValueError(
                f"best_of must be a positive odd integer, got: {self.best_of}"
            )
        if self.output_file is None and self.records_dir is None:
            raise ValueError(
                "the worker needs an output file, effect records, or both; "
                "with neither it would play matches and record nothing"
            )
