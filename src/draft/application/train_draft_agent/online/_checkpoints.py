"""The checkpoints an online run leaves: ``latest.pt`` every round, a best on every new
best anchor margin and a snapshot every ``--snapshot-every`` rounds, each recording the
run it came from (data-model §8, FR-027/FR-028).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from draft.application.progress_log import log
from draft.application.train_draft_agent.online._round_report import _fmt_margin
from draft.infrastructure.agent_checkpoints import RunCheckpoints

if TYPE_CHECKING:
    from draft.application.train_draft_agent.online._run import TrainDraftAgentOnlineConfig


def build_rl_metadata(
    config: TrainDraftAgentOnlineConfig, generation: int, lr_decay_count: int = 0,
) -> dict[str, Any]:
    """Gen-3's self-describing metadata — no critic/GAE/KL/entropy knobs exist.

    ``lr`` is the **base** rate, not the annealed value; ``lr_decay_count``
    records how far the run annealed (effective LR =
    ``lr × lr_decay_factor ** lr_decay_count``). The count is provenance only and
    is never read back — gen-3 has no ``--resume``, so restarting from a snapshot
    deliberately re-runs warmup and resets both the moments and the decay
    position (research D13).
    """
    return {
        "generation": generation + 1,
        "base_checkpoint": str(config.learner_checkpoint),
        "algorithm": "online-grpo",
        "lr": config.lr,
        # The learner's own, kept under its gen-2-era name for readers that
        # expect a single scalar; the map beside it records the whole field, so
        # a checkpoint states the conditions its margins were measured under.
        "rollout_temperature": config.rollout_temperature,
        "agent_temperatures": dict(config.agent_temperatures or {}),
        "drafts_per_round": config.drafts_per_round,
        "lr_decay_count": lr_decay_count,
    }


class OnlineCheckpoints:
    """Writes one run's checkpoints and names the last of each kind.

    ``generation`` is the starting checkpoint's lineage counter. No file has a best
    validation loss, because no validation set exists (FR-026).
    """

    def __init__(
        self, files: RunCheckpoints, config: TrainDraftAgentOnlineConfig, generation: int,
    ) -> None:
        self._files = files
        self._config = config
        self._generation = generation
        self.latest_path = files.latest_path
        self.snapshot_path: Path | None = None
        self.best_path: Path | None = None

    def after_round(self, rounds: int, lr_decays: int, new_best_margin: float | None) -> None:
        """Save the run after its ``rounds``-th round; ``new_best_margin`` is None when
        the round set no best.

        Every best has a file of its own: the margin lags the policy by about half the
        window, so the best weights may be a few rounds earlier and the history is worth
        keeping (FR-033).
        """
        metadata = self._metadata(lr_decays)
        self._files.save_latest(rounds, float("inf"), lr_decays, metadata)
        log(f"saved {self.latest_path} (round {rounds - 1})")
        if new_best_margin is not None:
            self.best_path = self._files.save_snapshot(rounds, lr_decays, metadata, best=True)
            log(f"best {self.best_path} (round {rounds - 1}, "
                f"margin {_fmt_margin(new_best_margin)})")
        if rounds % self._config.snapshot_every == 0:
            self.snapshot(rounds, lr_decays)

    def snapshot(self, rounds: int, lr_decays: int) -> None:
        self.snapshot_path = self._files.save_snapshot(
            rounds, lr_decays, self._metadata(lr_decays))
        log(f"snapshot {self.snapshot_path} (round {rounds})")

    def _metadata(self, lr_decays: int) -> dict[str, Any]:
        return build_rl_metadata(self._config, self._generation, lr_decays)
