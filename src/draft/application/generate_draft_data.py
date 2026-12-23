"""generate-draft-data supervisor: drive a Java draft worker, label + record drafts.

The Java ``DraftWorkerMain`` runs Forge's draft AI for all of a pod's drafters and streams
one ``<<DRAFT-EVENT-JSON>>`` transcript line per completed draft (boosters +
per-drafter agent, no deck/score). This supervisor reconstructs each drafter's drafted
pool from the booster geometry (FR-016), builds a 40-card deck per drafter with the
deck picker (default) or deck search, scores the non-basic subset with
the deck scorer, assembles a self-contained record, and appends it to
``drafts.jsonl``. A crashed worker is restarted until ``--n-drafts`` is reached
(FR-011); SIGINT stops cleanly.

Follows ``sealed/application/match_outcomes.py`` (run-id + crash-restart +
status loop), additionally consuming worker stdout (which the match supervisor
discards). Collaborators (deck labeler, worker launcher) are injectable so the
sentinel parsing, record assembly, and restart loop are unit-testable without a
live JVM.
"""

from __future__ import annotations

import signal
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from draft.application.progress_log import format_duration, log
from draft.domain.draft_record import Drafter, DraftRecord
from draft.infrastructure.draft_worker import (
    Abandoned,
    DraftTranscript,
    DraftWorker,
    DraftWorkerLaunch,
    MalformedPickRequest,
    PickRequest,
    start_draft_worker,
)
from draft.infrastructure.drafts_corpus import append_record, count_complete_records

if TYPE_CHECKING:
    from sealed.application.deck_building import Builder


def _progress_line(
    count: int, target: int, rate_per_min: float, elapsed: float,
) -> str:
    """Progress line with a recent-window throughput + ETA.

    ``rate_per_min`` is a rolling rate (drafts over the last window), not the
    lifetime average, so it reflects current speed and a responsive ETA rather
    than being dragged down by one-time startup cost.
    """
    parts = [
        f"  {count}/{target} drafts recorded",
        f"{rate_per_min:.1f}/min",
        f"{format_duration(elapsed)} elapsed",
    ]
    remaining = target - count
    if rate_per_min > 0 and remaining > 0:
        parts.append(f"ETA ~{format_duration(remaining / rate_per_min * 60)}")
    return " | ".join(parts)


@dataclass(kw_only=True)
class GenerateDraftDataConfig:
    n_drafts: int
    agent_mix: list[tuple[str, int]]
    set_code: str | None = None
    scorer_checkpoint: Path
    build_method: str = "picker"
    #: Required (by the CLI) only with ``build_method == "picker"``.
    picker_checkpoint: Path | None = None
    cards_path: Path
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None
    output_path: Path
    resume: bool = False
    # Live model-pilot additions (all optional; defaults preserve gen-1, SC-004).
    agent_checkpoints: dict[str, Path] = field(default_factory=dict)
    pick_mode: str = "argmax"
    temperature: float = 1.0
    seed: int | None = None
    max_consecutive_faults: int = 5
    # When set, the worker forces one drafter of every pod to this label if the
    # independent per-drafter mix draw produced none (spec 021 FR-003). ``None``
    # leaves sampling byte-for-byte as it was.
    required_agent: str | None = None
    #: Where a model-piloted drafter worker's stderr log (``worker-<run id>.log``) goes.
    worker_log_dir: Path


class DeckLabeler(Protocol):
    """Builds and scores the decks of one pod's draft pools."""

    def label(self, pools: list[list[str]]) -> list[tuple[list[str], float | None]]:
        """Each pool's deck and deck score; ``([], None)`` where none could be built."""
        ...


def assemble_record(
    transcript: DraftTranscript, run_id: str, labeler: DeckLabeler,
) -> DraftRecord:
    """A finished draft as a complete record, every drafter's pool labeled. A pool that
    yields no legal deck gives an empty deck and no score (FR-007, FR-014)."""
    labeled = labeler.label(transcript.draft_pools())
    return DraftRecord(
        draft_id=transcript.draft_id,
        run_id=run_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        drafters=[
            Drafter(agent=agent, deck=deck, deck_score=score)
            for agent, (deck, score) in zip(transcript.agents, labeled)
        ],
        boosters=transcript.boosters,
    )


# --------------------------------------------------------------------------- #
# Concrete labelers (build over torch; no Forge dependency)
# --------------------------------------------------------------------------- #

def build_labeler(
    config: GenerateDraftDataConfig, *, locator=None,
) -> DeckLabeler:
    """Construct the picker or search labeler from frozen checkpoints (FR-007/8).

    ``locator`` lets a caller supply its own :class:`ConvertedCards` so one
    memoizing instance serves the labeler, the pick services, and (for the online
    trainer) the training loader — decompressing each card's ``.npz`` once per
    run instead of once per consumer. Omitted, the labeler builds its own, which
    is what a single-use caller wants.
    """

    from run_files.torch_training import select_device
    from sealed.application.deck_building import Builder
    from sealed.infrastructure.card_files import ConvertedCards
    from sealed.infrastructure.checkpoints import load_scorer

    device = select_device()
    if locator is None:
        locator = ConvertedCards(
            config.cards_path, card_embeddings_path=config.card_embeddings_path,
        )

    scorer = load_scorer(config.scorer_checkpoint, device)

    if config.build_method == "search":
        builder = Builder.searching(scorer, locator)
    else:
        builder = Builder.picking(config.picker_checkpoint, locator)
    return _BuilderLabeler(builder, scorer, locator)


class _BuilderLabeler:
    """Builds each pool's deck with ``builder`` and scores it with ``scorer``."""

    def __init__(self, builder: Builder, scorer, cards) -> None:
        self._builder = builder
        self._scorer = scorer
        self._cards = cards

    def label(self, pools: list[list[str]]) -> list[tuple[list[str], float | None]]:
        """Label a whole pod, its decks scored in one forward pass. A pool the
        builder cannot build from (< 23 embeddable cards) is a failed build,
        ``([], None)``."""
        from sealed.application.deck_building import score_decks

        decks = self._builder.build_many(pools)
        built = [deck for deck in decks if deck is not None]
        scores = iter(score_decks(self._scorer, built, self._cards))
        return [([], None) if deck is None else (deck, float(next(scores))) for deck in decks]


# --------------------------------------------------------------------------- #
# Supervisor
# --------------------------------------------------------------------------- #

class MaxConsecutiveFaultsError(RuntimeError):
    """Raised when too many consecutive drafts abandon on a pick fault (FR-016)."""


@dataclass(frozen=True)
class _SupervisedRun:
    """What :meth:`GenerateDraftDataSupervisor._supervise` consumes records
    for: the worker launcher and labeler, the open output file, how many
    records exist (``count``, of which ``start_count`` predate this run) and the
    ``target``, and the monotonic time the run started."""

    launch: Callable[[], DraftWorker]
    labeler: DeckLabeler
    out: Any
    count: int
    target: int
    start_count: int
    start_time: float


class GenerateDraftDataSupervisor:
    """Spawn/restart the draft worker, label transcripts, append records."""

    STATUS_EVERY = 10  # log progress every N completed drafts

    def __init__(
        self,
        config: GenerateDraftDataConfig,
        *,
        labeler: DeckLabeler | None = None,
        launch_worker: Callable[[], DraftWorker] | None = None,
        registry: Any | None = None,
    ) -> None:
        self._config = config
        self._run_id = str(uuid.uuid4())
        self._labeler = labeler
        self._launch_worker = launch_worker
        self._registry = registry  # AgentRegistry | None (None ⇒ gen-1 path)
        self._consecutive_faults = 0
        self._shutdown = threading.Event()

    @property
    def run_id(self) -> str:
        return self._run_id

    def _build_registry(self) -> Any:
        from draft.application.piloted_drafters import AgentRegistry, Picking
        from sealed.infrastructure.card_files import ConvertedCards

        config = self._config
        return AgentRegistry.from_checkpoints(
            config.agent_checkpoints, {label for label, _ in config.agent_mix},
            ConvertedCards(config.cards_path, card_embeddings_path=config.card_embeddings_path),
            Picking(config.pick_mode, config.temperature, config.seed),
        )

    def _default_launch_worker(
        self, external_labels: frozenset[str],
    ) -> Callable[[], DraftWorker]:
        launch = DraftWorkerLaunch(
            agent_mix=self._config.agent_mix, set_code=self._config.set_code,
            external_agents=external_labels, run_id=self._run_id,
            required_agent=self._config.required_agent,
            log_dir=self._config.worker_log_dir,
        )
        return lambda: start_draft_worker(launch)

    def run(self) -> int:
        """Generate drafts until ``--n-drafts`` complete records exist. Returns the count."""
        out_path = self._config.output_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        count = count_complete_records(out_path) if self._config.resume else 0
        target = self._config.n_drafts
        if count >= target:
            log(f"Already have {count} >= {target} records in {out_path}; nothing to do.")
            return count

        labeler = self._labeler if self._labeler is not None else build_labeler(self._config)

        # Build the agent registry once (fail fast on bad labels/geometry, FR-011/
        # FR-012) before any worker launches. With no bound checkpoints the
        # registry stays None and the path is byte-for-byte gen-1 (SC-004).
        if self._registry is None and self._config.agent_checkpoints:
            self._registry = self._build_registry()
        external_labels = (
            self._registry.external_labels if self._registry is not None
            else frozenset()
        )
        launch = self._launch_worker or self._default_launch_worker(external_labels)

        self._install_signal_handlers()
        log(
            f"Run {self._run_id}: generating {target - count} more drafts "
            f"(have {count}) -> {out_path}"
        )
        if self._registry is not None:
            for label in sorted(self._config.agent_checkpoints):
                log(
                    f"  model agent: {label} -> "
                    f"{self._config.agent_checkpoints[label]} "
                    f"(pick-mode={self._config.pick_mode}"
                    + (f", seed={self._config.seed}" if self._config.seed is not None else "")
                    + ")"
                )

        start_count = count
        start_time = time.monotonic()
        open_mode = "a" if (self._config.resume or out_path.exists()) else "w"
        with open(out_path, open_mode, buffering=1, encoding="utf-8") as out:
            count = self._supervise(_SupervisedRun(
                launch=launch, labeler=labeler, out=out, count=count,
                target=target, start_count=start_count, start_time=start_time,
            ))

        elapsed = time.monotonic() - start_time
        produced = count - start_count
        rate = produced / elapsed * 60 if elapsed > 0 else 0.0
        log(
            f"Done: {count} records in {out_path} "
            f"({produced} this run in {format_duration(elapsed)}, {rate:.1f}/min)"
        )
        return count

    RATE_WINDOW_SECONDS = 20  # rolling window for the reported drafts/min

    def iter_records(
        self, launch: Callable[[], DraftWorker], labeler: DeckLabeler,
    ) -> Iterator[DraftRecord]:
        """Yield fully assembled, labeled draft records — endlessly.

        Launches a worker on the first ``next()``, keeps it alive across yields,
        and relaunches it on exit (crash or stdin EOF). Between pulls the
        generator is **suspended** and the worker stays resident: that suspension
        is the resident-worker mechanism the online loop needs (spec 021 FR-005),
        with no separate pause call and no per-round JVM startup.

        Back-pressure is safe by construction. The pick protocol is strictly
        synchronous, so as soon as the consumer stops reading, the worker blocks
        on stdin at the next model-piloted drafter's pick — it can neither run ahead nor
        fill the pipe. It also means no draft straddles a weight swap: every
        learner pick of a draft is answered by one policy version.

        Nothing is written to disk here — the consumer owns persistence, the
        record count, and any stopping condition. ``close()`` (or garbage
        collection) runs the ``finally`` that terminates the worker.
        """
        while not self._shutdown.is_set():
            worker = launch()
            exited = yield from self._records_of(worker, labeler)
            if not self._shutdown.is_set():
                reason = "exited" if exited else "crashed"
                log(f"Worker {reason} (code {worker.returncode}); restarting...")

    def _records_of(
        self, worker: DraftWorker, labeler: DeckLabeler,
    ) -> Generator[DraftRecord, None, bool]:
        """One worker's records; then it is stopped. Returns whether its output ended by
        itself, and not because it could no longer be answered."""
        try:
            for event in worker.events(self._shutdown):
                if isinstance(event, DraftTranscript):
                    yield from self._recorded(event, labeler)
                elif not self._handled(event, worker):
                    return False
            return True
        except MalformedPickRequest as exc:
            log(f"ERROR malformed pick request — dropping draft, restarting worker: {exc}")
            self._register_fault()
            return False
        finally:
            worker.stop()

    def _recorded(
        self, transcript: DraftTranscript, labeler: DeckLabeler,
    ) -> Iterator[DraftRecord]:
        """The draft's record, or nothing when it is malformed or cannot be labeled."""
        try:
            record = assemble_record(transcript, self._run_id, labeler)
        except Exception as exc:  # noqa: BLE001 — skip the draft, keep the worker
            log(f"Skipping unparseable transcript: {exc}")
            return
        self._consecutive_faults = 0
        self._forget(record.draft_id)
        yield record

    def _handled(self, event: PickRequest | Abandoned, worker: DraftWorker) -> bool:
        """Answer a pick request, or count an abandoned draft. False when the worker is
        gone: it died while the pick was computed, which is no pick fault."""
        if isinstance(event, PickRequest):
            return self._answered(event, worker)
        log(f"ERROR worker abandoned draft {event.draft_id}: {event.reason} — not recorded")
        self._forget(event.draft_id)
        self._register_fault()
        return True

    def _answered(self, request: PickRequest, worker: DraftWorker) -> bool:
        from draft.application.piloted_drafters import PickFault

        try:
            card = self._registry.pick(request)
        except PickFault as exc:
            log(
                f"ERROR pick fault on draft {request.draft_id} seat {request.seat} "
                f"(pack {request.pack_number} pick {request.pick_number}): {exc} "
                "— draft abandoned, not recorded"
            )
            self._forget(request.draft_id)
            self._register_fault()
            return worker.abort(request)
        if worker.answer(request, card):
            return True
        self._forget(request.draft_id)
        return False

    def _forget(self, draft_id: str) -> None:
        if self._registry is not None:
            self._registry.reset_draft(draft_id)

    def _supervise(self, run: _SupervisedRun) -> int:
        """Consume :meth:`iter_records` until ``run.target`` records exist on disk."""
        from collections import deque

        count, target, start_time = run.count, run.target, run.start_time

        # (monotonic time, count) samples for the rolling-window rate.
        samples: deque[tuple[float, int]] = deque([(start_time, count)])

        def windowed_rate(now: float, current: int) -> float:
            samples.append((now, current))
            # Trim to the window, but always keep at least the previous sample
            # (evict a left sample only when the next one is still in-window).
            # This way a log interval longer than the window — e.g. slow deck-search
            # builds logging every ~30s with a 20s window — still yields the
            # inter-log rate instead of a degenerate zero.
            while (
                len(samples) > 2
                and now - samples[1][0] > self.RATE_WINDOW_SECONDS
            ):
                samples.popleft()
            old_t, old_c = samples[0]
            interval = now - old_t
            return (current - old_c) / interval * 60 if interval > 0 else 0.0

        if count >= target:
            return count
        records = self.iter_records(run.launch, run.labeler)
        try:
            for record in records:
                append_record(run.out, record)
                count += 1
                produced = count - run.start_count
                # First draft confirms the pipeline is alive; then every
                # STATUS_EVERY drafts report throughput + ETA.
                if produced == 1 or count % self.STATUS_EVERY == 0:
                    now = time.monotonic()
                    log(_progress_line(
                        count, target, windowed_rate(now, count),
                        now - start_time,
                    ))
                if count >= target:
                    break
        finally:
            records.close()
        return count

    def _register_fault(self) -> None:
        self._consecutive_faults += 1
        if self._consecutive_faults >= self._config.max_consecutive_faults:
            raise MaxConsecutiveFaultsError(
                f"{self._consecutive_faults} consecutive pick-fault-abandoned "
                f"drafts (--max-consecutive-faults="
                f"{self._config.max_consecutive_faults}); aborting run"
            )

    def _install_signal_handlers(self) -> None:
        def handler(_signum, _frame) -> None:
            self._shutdown.set()

        try:
            signal.signal(signal.SIGINT, handler)
            signal.signal(signal.SIGTERM, handler)
        except ValueError:
            # Not on the main thread (e.g. under test); skip signal wiring.
            pass
