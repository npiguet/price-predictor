"""What MTGJSON says of a card's cheapest printing, and the formats it recognizes."""

from __future__ import annotations

from dataclasses import dataclass, field

from cards.domain.card_taxonomy import VALID_RARITIES

__all__ = ["RECOGNIZED_FORMATS", "PrintingData"]

RECOGNIZED_FORMATS = (
    "standard", "pioneer", "modern", "brawl", "legacy",
    "vintage", "pauper", "commander", "penny", "oathbreaker",
)

# Normalization constants for the cheapest-printing year: (year - YEAR_BASE) / YEAR_RANGE.
# 1993 → ~0.029, 2026 → 1.0. Used by both the sklearn feature engineer and
# the price transformer's printing-data encoder so they stay in lockstep.
YEAR_BASE = 1992
YEAR_RANGE = 34.0


@dataclass(frozen=True)
class PrintingData:
    """Printing data: reserve list, rarity, printings count, cheapest-printing year,
    legalities, ABU-only."""

    is_reserved: bool = False
    rarity: str = "rare"
    printings_count: int = 1
    cheapest_printing_year: int = 1993
    legalities: list[str] = field(default_factory=list)
    is_abu_only: bool = False

    def __post_init__(self) -> None:
        if self.rarity not in VALID_RARITIES:
            raise ValueError(
                f"rarity must be one of {sorted(VALID_RARITIES)}, got '{self.rarity}'"
            )
        self._check_counts()
        for fmt in self.legalities:
            if fmt not in RECOGNIZED_FORMATS:
                raise ValueError(
                    f"legality '{fmt}' not in RECOGNIZED_FORMATS"
                )

    def _check_counts(self) -> None:
        if self.printings_count < 1:
            raise ValueError(f"printings_count must be >= 1, got {self.printings_count}")
        if self.cheapest_printing_year < 1993:
            raise ValueError(
                f"cheapest_printing_year must be >= 1993, got {self.cheapest_printing_year}"
            )

    @classmethod
    def defaults(cls) -> PrintingData:
        """Return a PrintingData with all default values."""
        return cls(
            is_reserved=False,
            rarity="rare",
            printings_count=1,
            cheapest_printing_year=1993,
            legalities=list(RECOGNIZED_FORMATS),
        )

    def normalized_cheapest_printing_year(self) -> float:
        """Return ``cheapest_printing_year`` mapped to ``[0, 1]`` via the shared
        YEAR_BASE/YEAR_RANGE."""
        return min(max((self.cheapest_printing_year - YEAR_BASE) / YEAR_RANGE, 0.0), 1.0)
