"""Value objects for the card price predictor domain."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from price_predictor.domain.card_taxonomy import VALID_RARITIES

WUBRG: tuple[str, ...] = ("W", "U", "B", "R", "G")
COLORS = frozenset(WUBRG)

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

@dataclass(frozen=True)
class _MixedShard:
    """What one hybrid or Phyrexian shard adds: its mana value, its colours and
    which of the two kinds it is (a hybrid Phyrexian shard is both)."""

    value: int
    colors: str
    hybrid: bool = False
    phyrexian: bool = False


_COLOR_PAIRS = [a + b for a in WUBRG for b in WUBRG if a != b]

#: Every hybrid or Phyrexian shard, in Forge's compact spelling with the
#: converted text's slashes removed (``W/U`` and ``WU`` alike): two-colour
#: hybrid, Phyrexian, hybrid Phyrexian, two-generic hybrid (``2/W``, Forge's
#: ``2W``) and colourless hybrid (``C/W``). A hybrid symbol's mana value is its
#: largest component and it has each of its colours (CR 202.3, 105.2).
_MIXED_SHARDS: dict[str, _MixedShard] = {
    **{pair: _MixedShard(1, pair, hybrid=True) for pair in _COLOR_PAIRS},
    **{c + "P": _MixedShard(1, c, phyrexian=True) for c in WUBRG},
    **{pair + "P": _MixedShard(1, pair, hybrid=True, phyrexian=True) for pair in _COLOR_PAIRS},
    **{c + "2": _MixedShard(2, c, hybrid=True) for c in WUBRG},
    **{"2" + c: _MixedShard(2, c, hybrid=True) for c in WUBRG},
    **{"C" + c: _MixedShard(1, c, hybrid=True) for c in WUBRG},
}


class _ShardTally:
    """The running totals of one mana cost while its shards are read in order."""

    def __init__(self) -> None:
        self.total_cmc = 0.0
        self.generic = 0
        self.colorless = 0
        self.color_counts = {"W": 0, "U": 0, "B": 0, "R": 0, "G": 0}
        self.has_x = False
        self.has_hybrid = False
        self.has_phyrexian = False

    def add(self, shard: str) -> None:
        upper = shard.upper().replace("/", "")
        if upper == "X":
            self.has_x = True  # X contributes 0 to CMC
        elif upper in COLORS:
            self.color_counts[upper] += 1
            self.total_cmc += 1
        elif upper in ("C", "S"):
            # C is colorless mana, distinct from generic; S is snow, no color
            self.colorless += int(upper == "C")
            self.total_cmc += 1
        elif not self._add_mixed(upper):
            self._add_generic(shard)

    def _add_mixed(self, upper: str) -> bool:
        """Count a hybrid or Phyrexian shard; False when ``upper`` is neither.

        Each of its colours is marked present (1) for the multi-hot encoding,
        not counted.
        """
        mixed = _MIXED_SHARDS.get(upper)
        if mixed is None:
            return False
        self.has_hybrid |= mixed.hybrid
        self.has_phyrexian |= mixed.phyrexian
        self.total_cmc += mixed.value
        for c in mixed.colors:
            self._mark_present(c)
        return True

    def _mark_present(self, color: str) -> None:
        if color in COLORS:
            self.color_counts[color] = max(self.color_counts[color], 1)

    def _add_generic(self, shard: str) -> None:
        try:
            value = int(shard)
        except ValueError:
            return  # Unknown shard: skipped silently
        self.generic += value
        self.total_cmc += value


@dataclass(frozen=True)
class ManaCost:
    """Parsed representation of a mana cost in Forge format.

    Forge mana costs are space-separated shards like "2 W W" or "X R". A shard
    may also carry the converted text's slashes, as ``convert_mana_cost`` leaves
    them (``2 W/U W/P``): ``W/U`` and Forge's ``WU`` read alike.
    """

    total_mana_value: float
    generic_mana: int
    colorless_mana: int
    w: int
    u: int
    b: int
    r: int
    g: int
    color_count: int
    has_x: bool
    has_hybrid: bool
    has_phyrexian: bool

    @staticmethod
    def parse(raw: str) -> ManaCost | None:
        """Parse a Forge mana cost string into a ManaCost value object.

        Returns None if the cost is "no cost" (card cannot be cast).
        """
        stripped = raw.strip()
        if not stripped or stripped == "no cost":
            return None

        tally = _ShardTally()
        for shard in stripped.split():
            tally.add(shard)
        color_counts = tally.color_counts
        colors_present = sum(1 for v in color_counts.values() if v > 0)

        return ManaCost(
            total_mana_value=tally.total_cmc,
            generic_mana=tally.generic,
            colorless_mana=tally.colorless,
            w=color_counts["W"],
            u=color_counts["U"],
            b=color_counts["B"],
            r=color_counts["R"],
            g=color_counts["G"],
            color_count=colors_present,
            has_x=tally.has_x,
            has_hybrid=tally.has_hybrid,
            has_phyrexian=tally.has_phyrexian,
        )

    @staticmethod
    def parse_braces(cost: str | None) -> ManaCost | None:
        """Parse a mana cost in the converted cards' brace notation
        (``{2}{W/U}{W/P}``); None for an empty one."""
        return ManaCost.parse(" ".join(mana_cost_symbols(cost or "")))

    @property
    def colours(self) -> frozenset[str]:
        """The cost's colours: every colour one of its symbols has."""
        return frozenset(c for c in WUBRG if getattr(self, c.lower()) > 0)


_MANA_SYMBOL_RE = re.compile(r"\{([^}]+)\}")


def mana_cost_symbols(cost: str) -> list[str]:
    """The symbols of a brace-notation mana cost, in order:
    ``{2}{W/U}`` -> ``["2", "W/U"]``."""
    return _MANA_SYMBOL_RE.findall(cost)


def cost_colours(cost: str | None) -> frozenset[str]:
    """The colours of a brace-notation mana cost (CR 105.2, 202.2).

    A coloured symbol gives its colour, a hybrid or Phyrexian symbol each of
    its colours (``{W/U}`` white and blue, ``{2/W}``, ``{W/P}`` and ``{C/W}``
    white); generic, ``{C}``, ``{S}`` and ``{X}`` give none. Empty for a card
    without a mana cost.
    """
    mana = ManaCost.parse_braces(cost)
    return mana.colours if mana is not None else frozenset()
