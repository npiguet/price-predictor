"""Drafters a trained agent pilots: which agent names are models, and the card each
model takes when the draft worker asks.

Hides the state kept for every drafter between its picks, how a live pack reaches the
model, argmax against seeded sampling, and the checks of a name and of its checkpoint's
geometry against the live draft.
"""

from draft.application.piloted_drafters._registry import AgentRegistry, AgentRegistryError
from draft.application.piloted_drafters._service import AgentPickService, PickFault, Picking

__all__ = ["AgentPickService", "AgentRegistry", "AgentRegistryError", "PickFault", "Picking"]
