"""``train-draft-agent-rl`` (gen-2): policy-critic RL on a recorded corpus.

The corpus is one the reference checkpoint generated: its learner drafters' picks
feed the policy gradient, weighted by advantages from the critic, and a KL penalty
keeps the policy near the reference.

Hides how advantages are computed and refreshed, the check that the corpus and
the checkpoint belong together, the coefficient schedules and the loop.
"""

from draft.application.train_draft_agent.rl._run import (
    TrainDraftAgentRLConfig,
    TrainDraftAgentRLUseCase,
)

__all__ = ["TrainDraftAgentRLConfig", "TrainDraftAgentRLUseCase"]
