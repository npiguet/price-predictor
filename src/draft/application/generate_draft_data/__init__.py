"""[generate-draft-data] Whole pods drafted by the Java worker, every drafter's deck built
and scored, as records of a drafts corpus.

Hides the worker's restarts and its end, the routing of piloted drafters' picks, when
faults end a run, and how a pod's pools are labeled in one pass.
"""

from draft.application.generate_draft_data._command import (
    GenerateDraftDataConfig,
    generate_draft_data,
)
from draft.application.generate_draft_data._deck_labeler import deck_labeler
from draft.application.generate_draft_data._live_drafts import (
    LiveDrafts,
    MaxConsecutiveFaultsError,
)

__all__ = [
    "GenerateDraftDataConfig", "LiveDrafts", "MaxConsecutiveFaultsError", "deck_labeler",
    "generate_draft_data",
]
