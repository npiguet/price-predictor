"""Where a curated dataset puts a record (FR-089, FR-142)."""

from __future__ import annotations

from enum import StrEnum


class Stratum(StrEnum):
    TRAINING = "training"
    CARD_DISJOINT = "card-disjoint"
    GAME_DISJOINT = "game-disjoint"
    #: A slice of card-disjoint, its records written twice: the resolutions
    #: acting through a held-out text, which ``validation_samples`` draws the
    #: card-disjoint sample's resolution classes from first and the trainer
    #: reports the size of. Its count overlaps card-disjoint's.
    GATE_ONE = "gate-one"
    #: Held-out games the card-disjoint cap declined; counted, never written.
    DROPPED_HELD_OUT = "dropped-held-out"
    #: Records of training games acting through a held-out ability text;
    #: counted, never written, while the rest of the game still trains.
    DROPPED_HELD_OUT_TEXT = "dropped-held-out-text"
    #: Records of games the survey never saw, which a shard growing between
    #: the survey and the write pass adds: never placed, so counted and
    #: never written, since one may name a held-out card.
    DROPPED_UNSURVEYED = "dropped-unsurveyed"
    #: Records of gen-3 games whose shard holds no game-end marker: a
    #: game cut by a killed worker or one that threw, its records incomplete;
    #: counted, never written.
    DROPPED_CUT = "dropped-cut"
    #: Records acting through an excluded card (one no sealed pool deals,
    #: ``card_printings``) or an altered copy of one, in any game: counted,
    #: never written, while the rest of the game is placed as before.
    DROPPED_EXCLUDED_CARD = "dropped-excluded-card"


class Half(StrEnum):
    """One half of a validation stratum, split by game (FR-070): the selection
    half feeds the control score, the reporting half scores the selected
    checkpoint."""

    SELECTION = "selection"
    REPORTING = "reporting"


#: The strata a build writes a directory for, in report order.
OUTPUT_STRATA: tuple[Stratum, ...] = (
    Stratum.TRAINING, Stratum.CARD_DISJOINT, Stratum.GAME_DISJOINT, Stratum.GATE_ONE,
)
#: The strata a build counts and never writes, in report order.
DROPPED_STRATA: tuple[Stratum, ...] = (
    Stratum.DROPPED_HELD_OUT, Stratum.DROPPED_HELD_OUT_TEXT, Stratum.DROPPED_UNSURVEYED,
    Stratum.DROPPED_CUT, Stratum.DROPPED_EXCLUDED_CARD,
)
#: The two strata the trainer validates on, each with a fixed sample.
VALIDATION_STRATA: tuple[Stratum, ...] = (Stratum.CARD_DISJOINT, Stratum.GAME_DISJOINT)
