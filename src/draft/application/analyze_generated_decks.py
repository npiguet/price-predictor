"""[analyze-generated-decks] The decks and the deck scores of one agent's drafters in a
drafts corpus. Their composition report is ``sealed``'s."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median

from draft.domain.draft_record import Drafter, DraftRecord
from sealed.domain.deck import Deck, GeneratedDeck

__all__ = ["agent_decks"]


@dataclass(frozen=True)
class AgentDecks:
    """The built decks of one agent's drafters."""

    decks: list[GeneratedDeck]
    #: Every agent name of the corpus, sorted.
    available_agents: list[str]
    #: The mean and the median of their deck scores, as the report prints them.
    score_section: str


def agent_decks(records: list[DraftRecord], agent: str) -> AgentDecks:
    """The decks of ``agent``'s drafters; a drafter no deck could be built for is left out."""
    built = [
        (record.boosters[0].set_code, drafter)
        for record in records for drafter in record.drafters
        if drafter.agent == agent and drafter.deck
    ]
    return AgentDecks(
        decks=[GeneratedDeck(label=agent, set_code=set_code, deck=Deck.of(drafter.deck))
               for set_code, drafter in built],
        available_agents=sorted({d.agent for record in records for d in record.drafters}),
        score_section=_score_section(agent, [drafter for _, drafter in built]),
    )


def _score_section(agent: str, drafters: list[Drafter]) -> str:
    lines = ["=== Deck score (per label) ==="]
    scores = [drafter.deck_score for drafter in drafters]
    if scores:
        lines.append(
            f"  {agent} : mean={mean(scores):.2f} median={median(scores):.2f} (n={len(scores)})")
    return "\n".join(lines)
