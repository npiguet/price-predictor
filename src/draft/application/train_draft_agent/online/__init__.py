"""``train-draft-agent-online`` (gen-3): generate, update, discard.

One process drafts pods with the policy being trained, takes one pass of
group-relative policy optimization over the learner drafters' picks, drops them
and goes on, against a mix of Forge and frozen agents.

Hides the rounds, the order in which models are built, the diagnostics sweep, the
anchor window that names the best checkpoint, and the text of a round's log lines,
which :func:`parse_round_log` reads back.
"""

from draft.application.train_draft_agent.online._config_validation import (
    OnlineConfigError,
    validate_config,
)
from draft.application.train_draft_agent.online._round_log import parse_round_log
from draft.application.train_draft_agent.online._run import (
    TrainDraftAgentOnlineConfig,
    TrainDraftAgentOnlineUseCase,
)

__all__ = [
    "OnlineConfigError",
    "TrainDraftAgentOnlineConfig",
    "TrainDraftAgentOnlineUseCase",
    "parse_round_log",
    "validate_config",
]
