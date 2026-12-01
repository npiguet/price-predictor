"""The knowledge probes' named vocabularies.

What a probe target is scored by and read at, its family, the rungs of the
read-out ladder and the two probe types fitted at them, the halves of the
selection set and the split of the line ladder, the board sweeps and the two
wordings the activated-damage sweep reads, and the edits the condition and
anthem probes make to a record.

Each is a ``StrEnum``: a member is the string it names, so it serialises to the
same JSON, keys a dict the same and compares equal to the bare string a
scorecard read back holds.

Nothing here does work at import time.
"""

from __future__ import annotations

from enum import StrEnum


class TargetKind(StrEnum):
    """How a target is scored: AUC for a yes/no answer, R² for an amount."""

    BINARY = "binary"
    AMOUNT = "amount"


class Scope(StrEnum):
    """What a target is read at: one ability text, two texts, a record at
    ``[ACT]``, or one entity of a record's board at its ``[CARD]`` slot."""

    LINE = "line"
    PAIR = "pair"
    ACT = "act"
    ENTITY = "entity"

    @property
    def board_dependent(self) -> bool:
        """A record's target, read at every rung of the ladder; the line and
        pair targets read ``e`` alone."""
        return self in (Scope.ACT, Scope.ENTITY)


class Family(StrEnum):
    """The ten probe families (FR-079)."""

    MAGNITUDES = "magnitudes"
    MANA_PRODUCTION = "mana-production"
    MANA_USAGE = "mana-usage"
    TIMING_COSTS = "timing-costs"
    INTERACTIONS = "interactions"
    SIDE = "side"
    EVASION_BLOCKING = "evasion-blocking"
    TARGET_LEGALITY = "target-legality"
    DURATION_REPEATABILITY = "duration-repeatability"
    STATE_DEPENDENCE = "state-dependence"


class Rung(StrEnum):
    """The read-out ladder's rungs (``ladder``); ``1-acting`` is rung 1 over the
    lines a line ladder also reads at ``[ACT]``."""

    RAW = "0"
    E = "1"
    WIDTH = "1w"
    VALUES = "1o"
    TRUNK = "2"
    HEAD = "3"
    E_ACTING = "1-acting"


class ProbeType(StrEnum):
    """The two probes fitted at every probed rung."""

    LINEAR = "linear"
    MLP = "mlp"


#: The probe types in the order every ladder fits and reports them.
PROBE_TYPES: tuple[ProbeType, ...] = tuple(ProbeType)


class Half(StrEnum):
    """The two halves of a validation stratum, as the selection set names them."""

    SELECTION = "selection"
    REPORTING = "reporting"

    @classmethod
    def chosen(cls, choice: str) -> tuple[Half, ...]:
        """The halves a ``--half`` choice reads: one of them, or ``both``,
        selection first."""
        return tuple(cls) if choice == BOTH_HALVES else (cls(choice),)


#: The ``--half`` choice that reads both halves.
BOTH_HALVES = "both"


class LineSplit(StrEnum):
    """A line ladder's split: texts printed only on held-out cards, and the rest."""

    HELD_OUT = "held-out"
    TRAINED = "trained"


class Sweep(StrEnum):
    """The board sweeps (``sweeps``)."""

    TOUGHNESS = "toughness"
    AFFORDABILITY = "affordability"
    BOARD_SIZE = "board_size"
    DAMAGE = "damage"
    ACTIVATED_DAMAGE = "activated_damage"


class Wording(StrEnum):
    """The activated-damage sweep's two readings of the acting text."""

    AS_WRITTEN = "any target"
    TARGET_CREATURE = "target creature"


class Edit(StrEnum):
    """A record as collected, and each edit the condition and anthem probes read
    it under."""

    AS_COLLECTED = "as collected"
    WHOSE_TURN = "whose turn"
    PHASE = "phase"
    SPLIT_SECOND_ADDED = "split second added"
    SPLIT_SECOND_REMOVED = "split second removed"
    ANTHEM_DESTROYED = "anthem destroyed"


class ConditionSubset(StrEnum):
    """The condition probe's five subsets (``conditions``)."""

    RESTRICTION = "restriction"
    CASTING_SPEED = "casting-speed"
    SPLIT_SECOND = "split-second"
    STATIC = "static"
    CLAUSE = "clause"
