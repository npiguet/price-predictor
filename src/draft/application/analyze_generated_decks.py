"""Draft-side adapter for ``draft analyze-generated-decks``.

Sources decks from a ``drafts.jsonl`` corpus instead of a generated-decks file:
each drafter's built ``deck`` becomes a :class:`GeneratedDeck` (label = the drafter's
agent, set code = the draft's set), which feeds the shared composition engine in
:mod:`sealed.application.analyze_generated_decks`. Because the corpus also
carries each drafter's ``deck_score`` (which generated-decks files lack), this
module additionally summarizes per-label deck score — the agent-vs-Forge
headline — printed above the composition report.

``draft`` importing ``sealed`` is the allowed one-way dependency.
"""

from __future__ import annotations

from collections.abc import Iterable
from statistics import mean, median

from draft.domain.draft_geometry import Drafter, DraftRecord
from sealed.domain.deck import Deck
from sealed.infrastructure.pool_file_reader import GeneratedDeck


def available_agents(records: Iterable[DraftRecord]) -> list[str]:
    """Sorted distinct agent/label values present across all drafters."""
    return sorted({drafter.agent for record in records for drafter in record.drafters})


def generated_decks_from_drafts(
    records: Iterable[DraftRecord],
    agent: str | None = None,
) -> list[GeneratedDeck]:
    """One :class:`GeneratedDeck` per built drafter across all records.

    The drafter's ``agent`` is the deck label and the draft's set (from its first
    booster) is the set code. Drafters whose build failed (empty ``deck``) are
    skipped, matching the ``deck_score is None`` convention. When ``agent`` is
    given, only drafters piloted by that agent are included.
    """
    decks: list[GeneratedDeck] = []
    for record in records:
        if not record.boosters:
            continue
        set_code = record.boosters[0].set_code
        decks.extend(
            GeneratedDeck(label=drafter.agent, set_code=set_code, deck=Deck.of(drafter.deck))
            for drafter in record.drafters
            if _piloted_by(drafter, agent) and drafter.deck
        )
    return decks


def _piloted_by(drafter: Drafter, agent: str | None) -> bool:
    """Whether ``drafter`` is one of ``agent``'s (every drafter when ``agent`` is None)."""
    return agent is None or drafter.agent == agent


def deck_score_summary(
    records: Iterable[DraftRecord],
    agent: str | None = None,
) -> list[tuple[str, float, float, int]]:
    """Per-label ``(mean, median, n)`` deck score, sorted by label.

    Aggregates each drafter's ``deck_score`` across every record, skipping drafters whose
    score is ``None`` (failed build). When ``agent`` is given, only that agent's
    drafters are summarized. Labels with no scored drafter are omitted.
    """
    scores_by_label: dict[str, list[float]] = {}
    for record in records:
        for drafter in record.drafters:
            if not _piloted_by(drafter, agent):
                continue
            if drafter.deck_score is None:
                continue
            scores_by_label.setdefault(drafter.agent, []).append(drafter.deck_score)
    return [
        (label, mean(scores), median(scores), len(scores))
        for label, scores in sorted(scores_by_label.items())
    ]


def format_deck_score_section(
    summary: list[tuple[str, float, float, int]],
) -> str:
    """Render the ``=== Deck score (per label) ===`` block."""
    lines = ["=== Deck score (per label) ==="]
    if not summary:
        lines.append("  (no scored decks)")
        return "\n".join(lines)
    width = max(len(label) for label, _, _, _ in summary)
    for label, mean_score, median_score, n in summary:
        lines.append(
            f"  {label:<{width}} : mean={mean_score:.2f} "
            f"median={median_score:.2f} (n={n})"
        )
    return "\n".join(lines)
