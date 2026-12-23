"""``train-draft-agent`` (gen-1): an imitation policy and a Monte-Carlo critic.

Both heads are trained jointly from a drafts corpus: the policy on the picks of
the agents it imitates, the critic on each drafter's pod-relative deck score.

Hides how a corpus becomes padded batches, the draft-disjoint split, the joint
loss, when an eval falls and when a run stops, and what a resumed run inherits.
"""

from draft.application.train_draft_agent.imitation._run import (
    TrainDraftAgentConfig,
    TrainDraftAgentUseCase,
)

__all__ = ["TrainDraftAgentConfig", "TrainDraftAgentUseCase"]
