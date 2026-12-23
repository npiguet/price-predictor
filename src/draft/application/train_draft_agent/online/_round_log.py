"""Read a ``train-draft-agent-online`` log back into its per-round figures.

The inverse of :func:`draft.application.train_draft_agent.online._round_report.format_round_lines`
(the round block) and of the ``best anchor margin`` line of
:func:`draft.application.train_draft_agent.online._run_report.format_final_summary`, each as
``progress_log.log`` prints it. Kept beside the formatters so the read and write
sides of the log cannot drift: a change to a format string breaks the
round-trip test, not a probe's silent regex.

A round's figures, keyed as below; a percentage is read back as a fraction:

- summary line: ``round``;
- ``reward``: ``learner_drafters``, ``r_mean``, ``r_std``, ``a_std``, ``a_near0``,
  ``a_big``, ``a_max``;
- ``explore``: ``entropy``, ``ppl``, ``off_argmax``;
- ``movement``: ``mean_logpi``, ``policy_loss``, ``grad_norm``, ``kl_step``,
  ``kl_init``, ``lr``;
- ``progress``: ``margin``, ``window`` (absent while the margin is ``n/a``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

#: A round's summary line, behind ``_log``'s ``[timestamp]`` prefix.
_ROUND = re.compile(r"^\[[^\]]+\]\s+round (\d+) \|")
_BEST = re.compile(r"best anchor margin: ([-+][\d.]+) at round (\d+)")
_REWARD = re.compile(
    r"reward\s+: learner drafters=(\d+) R mean=([-+][\d.]+) std=([\d.]+) \| "
    r"A std=([\d.]+) \|A\|<0\.1=([\d.]+)% \|A\|>0\.5=([\d.]+)% max\|A\|=([\d.]+)")
_EXPLORE = re.compile(r"explore\s+: H=([\d.]+) ppl=([\d.]+) off-argmax=([\d.]+)%")
_MOVE = re.compile(
    r"movement\s+: mean logpi=([-+][\d.]+) policy_loss=([-+][\d.]+) "
    r"grad_norm=([\d.]+) KL\(prev\|\|new\)=([\d.]+) KL\(init\|\|new\)=([\d.]+) "
    r"lr=([\d.eE+-]+)")
_PROGRESS = re.compile(r"progress\s+: anchor margin=([-+][\d.]+).*window=(\d+) drafts")


def _reward(m: re.Match) -> dict:
    return dict(learner_drafters=int(m.group(1)), r_mean=float(m.group(2)),
                r_std=float(m.group(3)), a_std=float(m.group(4)),
                a_near0=float(m.group(5)) / 100,
                a_big=float(m.group(6)) / 100, a_max=float(m.group(7)))


def _explore(m: re.Match) -> dict:
    return dict(entropy=float(m.group(1)), ppl=float(m.group(2)),
                off_argmax=float(m.group(3)) / 100)


def _movement(m: re.Match) -> dict:
    return dict(mean_logpi=float(m.group(1)), policy_loss=float(m.group(2)),
                grad_norm=float(m.group(3)), kl_step=float(m.group(4)),
                kl_init=float(m.group(5)), lr=float(m.group(6)))


def _progress(m: re.Match) -> dict:
    return dict(margin=float(m.group(1)), window=int(m.group(2)))


#: The detail lines of a round's block, tried in this order.
_DETAILS: tuple[tuple[re.Pattern, Callable[[re.Match], dict]], ...] = (
    (_REWARD, _reward), (_EXPLORE, _explore), (_MOVE, _movement), (_PROGRESS, _progress),
)


@dataclass
class RoundLog:
    """The rounds of one log, in round order, and the run's best anchor margin.

    ``rounds`` holds only the rounds that trained (a skipped round prints no
    ``movement`` line). ``best_margin``/``best_round`` are the first ``best
    anchor margin`` line's, None when the log has none.
    """

    rounds: list[dict] = field(default_factory=list)
    best_margin: float | None = None
    best_round: int | None = None


class _Reader:
    """The rounds seen so far; the first block of a round number wins."""

    def __init__(self) -> None:
        self.seen: dict[int, dict] = {}
        self.current: dict | None = None
        self.log = RoundLog()

    def read(self, line: str) -> None:
        if (m := _ROUND.search(line)):
            self._open(int(m.group(1)))
        elif (m := _BEST.search(line)):
            self._best(m)
        elif self.current is not None:
            self.current.update(_details(line))

    def _open(self, number: int) -> None:
        """Start round ``number``'s block, or ignore it when it was seen: a
        hand-written note that re-quotes an earlier round adds no row."""
        self.current = None if number in self.seen else {"round": number}
        if self.current is not None:
            self.seen[number] = self.current

    def _best(self, m: re.Match) -> None:
        if self.log.best_margin is None:
            self.log.best_margin, self.log.best_round = float(m.group(1)), int(m.group(2))

    def result(self) -> RoundLog:
        self.log.rounds = [self.seen[r] for r in sorted(self.seen) if "kl_step" in self.seen[r]]
        return self.log


def _details(line: str) -> dict:
    """The figures of the first detail line ``line`` is; empty for any other line."""
    return next((parse(m) for pattern, parse in _DETAILS if (m := pattern.search(line))), {})


def parse_round_log(lines: Iterable[str]) -> RoundLog:
    """The rounds and the best anchor margin of a log's ``lines``."""
    reader = _Reader()
    for line in lines:
        reader.read(line)
    return reader.result()
