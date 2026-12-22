"""What each listed directed-fork rule still needs within a ``match-outcomes``
run, and the probability that follows.

A rule's registered scenario variants all have one polarity (``fires`` or
``does_not_fire``), so each fork it keeps adds a game to that polarity. The
supervisor starts from the records the polarity has in the counts
``--directed-fork-probabilities`` names, adds the forks the workers' status
lines report kept (``price_predictor.domain.worker_status``) and
recomputes the rule's probability with the formula ``collect-altered-cards`` uses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from sealed.domain.collection_settings._fork_probability import directed_fork_probability

#: The tally's count of the forks a rule kept.
_KEPT = "kept"


@dataclass(frozen=True)
class DirectedRuleNeed:
    """The one polarity a rule's registered scenario variants have, and the
    records the counts give it there."""

    polarity: str
    records: int


@dataclass(frozen=True)
class DirectedForkNeeds:
    """Each rule's need, and the records a polarity needs."""

    count_per_polarity: int
    rules: Mapping[str, DirectedRuleNeed]

    def probabilities(
        self, tally: Mapping[str, Mapping[str, int]] | None = None,
    ) -> dict[str, float]:
        """Each rule's probability once the forks ``tally`` (``{rule: {count
        name: n}}``, the run's summed tally) reports kept are added to its
        polarity; without a tally, the starting probabilities. A tallied rule
        this does not name gets none."""
        tally = tally or {}
        return {
            rule: directed_fork_probability(
                [need.records + tally.get(rule, {}).get(_KEPT, 0)], self.count_per_polarity)
            for rule, need in self.rules.items()
        }
