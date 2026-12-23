"""Append labeled drafts to a corpus until it holds the asked number."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from draft.application.generate_draft_data._deck_labeler import deck_labeler
from draft.application.generate_draft_data._live_drafts import LiveDrafts
from draft.application.piloted_drafters import AgentRegistry, Picking
from draft.application.progress_log import format_duration, log
from draft.domain.draft_record import DraftRecord
from draft.infrastructure.draft_worker import DraftWorkerLaunch
from draft.infrastructure.drafts_corpus import append_record, count_complete_records
from sealed.infrastructure.card_files import ConvertedCards

_PROGRESS_EVERY = 10
_RATE_WINDOW_SECONDS = 20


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
    #: The agents that pilot drafters, by agent name, and how all of them pick.
    agent_checkpoints: dict[str, Path] = field(default_factory=dict)
    pick_mode: str = "argmax"
    temperature: float = 1.0
    seed: int | None = None
    max_consecutive_faults: int = 5
    #: Where a model-piloted drafter worker's stderr log (``worker-<run id>.log``) goes.
    worker_log_dir: Path


def generate_draft_data(config: GenerateDraftDataConfig) -> int:
    """Draft until ``config.output_path`` holds ``n_drafts`` records, those already there
    counted when resuming, or an interrupt. Returns how many are counted."""
    corpus = config.output_path
    corpus.parent.mkdir(parents=True, exist_ok=True)
    have = count_complete_records(corpus) if config.resume else 0
    if have >= config.n_drafts:
        log(f"Already have {have} >= {config.n_drafts} records in {corpus}; nothing to do.")
        return have

    drafts = _live_drafts(config)
    log(
        f"Run {drafts.run_id}: generating {config.n_drafts - have} more drafts "
        f"(have {have}) -> {corpus}"
    )
    _log_agents(config)
    progress = _Progress(have, config.n_drafts)
    records = drafts.records()
    try:
        _append(records, corpus, progress)
    finally:
        records.close()
    log(progress.closing_line(corpus))
    return progress.count


def _live_drafts(config: GenerateDraftDataConfig) -> LiveDrafts:
    """Everything is loaded, and every agent name checked, before a worker starts."""
    cards = ConvertedCards(config.cards_path, card_embeddings_path=config.card_embeddings_path)
    labeler = deck_labeler(
        config.scorer_checkpoint, config.build_method, cards, config.picker_checkpoint)
    agents = None
    if config.agent_checkpoints:
        agents = AgentRegistry.from_checkpoints(
            config.agent_checkpoints, {label for label, _ in config.agent_mix}, cards,
            Picking(config.pick_mode, config.temperature, config.seed))
    return LiveDrafts(
        DraftWorkerLaunch(
            agent_mix=config.agent_mix, set_code=config.set_code,
            log_dir=config.worker_log_dir),
        labeler, agents, max_consecutive_faults=config.max_consecutive_faults)


def _log_agents(config: GenerateDraftDataConfig) -> None:
    seed = f", seed={config.seed}" if config.seed is not None else ""
    for label, path in sorted(config.agent_checkpoints.items()):
        log(f"  model agent: {label} -> {path} (pick-mode={config.pick_mode}{seed})")


def _append(records: Iterator[DraftRecord], corpus: Path, progress: _Progress) -> None:
    """Write each record as it arrives, until the target or the records' end."""
    with open(corpus, "a", buffering=1, encoding="utf-8") as out:
        for record in records:
            append_record(out, record)
            progress.add()
            if progress.count >= progress.target:
                return


class _Progress:
    """The records counted so far, reported at the first one of the run, which shows that
    the pipeline works, and then at every tenth."""

    def __init__(self, have: int, target: int) -> None:
        self.count = have
        self.target = target
        self._have = have
        self._started = time.monotonic()
        self._samples = deque([(self._started, have)])

    def add(self) -> None:
        self.count += 1
        if self.count - self._have == 1 or self.count % _PROGRESS_EVERY == 0:
            now = time.monotonic()
            log(_progress_line(
                self.count, self.target, self._recent_rate(now), now - self._started))

    def _recent_rate(self, now: float) -> float:
        """Drafts per minute over the last window, or since the last report when that is
        longer ago: the startup must not weigh on the ETA."""
        samples = self._samples
        samples.append((now, self.count))
        while len(samples) > 2 and now - samples[1][0] > _RATE_WINDOW_SECONDS:
            samples.popleft()
        since, count_then = samples[0]
        return _per_minute(self.count - count_then, now - since)

    def closing_line(self, corpus: Path) -> str:
        elapsed = time.monotonic() - self._started
        produced = self.count - self._have
        return (
            f"Done: {self.count} records in {corpus} ({produced} this run in "
            f"{format_duration(elapsed)}, {_per_minute(produced, elapsed):.1f}/min)")


def _per_minute(count: int, seconds: float) -> float:
    return count / seconds * 60 if seconds > 0 else 0.0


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
