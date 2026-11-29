"""The exact-duplicate check: records byte-identical to an earlier one of their
game, judged over the games that ended with their game-end marker."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

from effects.application.corpus_validation.envelope_checks import kind_label
from effects.application.corpus_validation.findings import (
    Finding,
    RateReading,
    Share,
    Thresholds,
    ceiling_finding,
)
from effects.application.corpus_validation.ports import RecordRenderer
from effects.domain.canonical_digest import canonical_digest
from effects.domain.records import EffectRecord, is_game_end

#: Envelope fields that say when a record was written rather than what it says,
#: blanked before hashing; ``mode`` is constant within a run.
_IDENTITY_FIELDS = (
    "record_id", "run_id", "timestamp", "game_id",
    "link_id", "mirror_of", "variant_of", "mode",
)


def _digest(record: EffectRecord, render: RecordRenderer) -> bytes:
    """A record's content, identity stripped, as 16 bytes. Rendered through the
    writer (``render``), so a field added later is covered without being added
    here."""
    data = render(record)
    for name in _IDENTITY_FIELDS:
        data.pop(name, None)
    return canonical_digest(data)


class Duplicates:
    """Records byte-identical to an earlier one in the same game, per kind,
    judged over the games that ended with their game-end marker.

    A game without one was cut, and ``build-corpus`` drops it whole, so its
    records never reach training: a cut game caught in a loop Forge does not
    end (two Faceless Butchers exiling each other) repeats one record thousands
    of times until the worker is recycled, which says nothing of the corpus.
    Its records are held per game and judged once its marker arrives.
    """

    def __init__(self, render: RecordRenderer) -> None:
        self.render = render
        #: Per kind label: how many records of ended games repeat an earlier one of their game.
        self.by_kind: dict[str, Share] = defaultdict(Share)
        #: game_id -> the digest of every record it has shown.
        self.digests: dict[str, set[bytes]] = defaultdict(set)
        #: game_id -> per kind label, the records of a game whose marker has not come yet.
        self.pending: dict[str, dict[str, Share]] = defaultdict(lambda: defaultdict(Share))
        self.ended: set[str] = set()

    def add(self, record: EffectRecord) -> None:
        digest = _digest(record, self.render)
        game = self.digests[record.game_id]
        self._tally(record.game_id)[kind_label(record)].note(digest in game)
        game.add(digest)
        if is_game_end(record):
            self._close(record.game_id)

    def _tally(self, game_id: str) -> dict[str, Share]:
        """Where a record of ``game_id`` is counted: judged once the game has ended."""
        return self.by_kind if game_id in self.ended else self.pending[game_id]

    def _close(self, game_id: str) -> None:
        """Judge the records ``game_id`` held back, its marker having come."""
        self.ended.add(game_id)
        for label, share in self.pending.pop(game_id, {}).items():
            judged = self.by_kind[label]
            judged.hit += share.hit
            judged.seen += share.seen

    def _cut(self) -> str:
        """The records left out: those of games no marker ended."""
        held = Share.total(share for kinds in self.pending.values() for share in kinds.values())
        return (
            f"{held.seen} records of {len(self.pending)} games without a game-end marker "
            "not judged"
        )

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        kinds = sorted(self.by_kind.items())
        # A kind of two records with one repeat reads 50%: only kinds holding
        # enough records are judged, every kind is listed.
        judged = [share for _, share in kinds if share.seen >= limits.min_duplicate_kind_records]
        worst = max((share.rate for share in judged), default=0.0)
        overall = Share.total(self.by_kind.values())
        yield ceiling_finding(
            report=RateReading(
                name="exact duplicates within a game stay rare, per kind",
                rate=worst,
                measured=lambda limit: (
                    f"{overall.hit}/{overall.seen} overall ({overall.rate:.1%}); "
                    f"worst of the {len(judged)} kinds with at least "
                    f"{limits.min_duplicate_kind_records} records {worst:.1%}, {limit}; "
                    f"{self._cut()}"
                ),
                detail=(
                    f"{label}: {share.hit}/{share.seen} ({share.rate:.1%})"
                    for label, share in kinds
                ),
            ),
            ceiling=limits.max_duplicate_rate,
        )
