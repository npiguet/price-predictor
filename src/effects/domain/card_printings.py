"""The cards the corpus deals no deck and trains no record of: those Forge
prints only in online, Un-set or Vanguard editions, Alchemy's rebalanced
cards, and every card whose script makes cards.

A sealed pool is opened from a sealed-legal set's boosters, and the connector
keeps every edition of type ``ONLINE`` (Magic Online and Arena releases,
Alchemy among them) or ``FUNNY`` (the Un-sets) out of that list
(``BoosterTemplates.NOT_SEALED_LEGAL_TYPES``); the corpus adds ``OTHER``
(Vanguard). A card is **excluded** when
every listing of it in Forge's editions (``forge-gui/res/editions/*.txt``),
an edition of type ``PROMO`` left out (a promo reprint alone keeps no card
in), is such an edition's, or a ``[rebalanced]`` section's (Alchemy's rebalanced
cards are listed in the paper set they rebalance, and exist on Arena alone),
and whenever its name starts with ``A-``, Forge's name for every rebalanced
card, an edition lists it or not; and whenever its Forge script uses the
``MakeCard`` API anywhere (a spell, an ability, an SVar a trigger or static
executes: :func:`makes_cards`), whatever its editions. Forge's
``MakeCardEffect`` is the one writer of a record's ``card_made`` event, and
no format the corpus serves plays such a card. Any other card no edition but
a promo one lists is not excluded.

The editions are read as Forge's ``CardEdition.Reader`` reads them: the
``Type=`` of ``[metadata]`` and the card names of the sections it parses as
collector-numbered listings (:data:`LISTING_SECTIONS`), each line by its
``CARD_PATTERN``. Reading the files is ``infrastructure/card_editions.py``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from effects.domain.altered_card_scripts import altered_card_source, script_card_name
from effects.domain.canonical_digest import canonical_sha256
from effects.domain.card_names import fold_card_name
from effects.domain.provenance import SourceTree, split_script_file

#: The edition types no sealed-legal set has, as Forge's ``CardEdition.Type``
#: names them (``BoosterTemplates.NOT_SEALED_LEGAL_TYPES``).
NOT_SEALED_LEGAL_TYPES: frozenset[str] = frozenset({"ONLINE", "FUNNY"})
#: The edition types a card listed only in is excluded: the sealed rule's,
#: and ``OTHER``, the corpus's own addition. Forge's two ``OTHER`` editions
#: are Vanguard's (Magic Online Avatars, Vanguard Series), whose avatars no
#: format the corpus serves plays; the sealed rule never needed them, since
#: neither edition has a booster to open.
EXCLUDED_EDITION_TYPES: frozenset[str] = NOT_SEALED_LEGAL_TYPES | {"OTHER"}

#: The edition type no listing of which is judged: a promo reprint (Arena
#: League's Booster Tutor) neither keeps a card in nor lists it.
PROMO_TYPE = "PROMO"

#: The edition sections Forge reads as card listings
#: (``CardEdition.EditionSectionWithCollectorNumbers``); every other section
#: is metadata, tokens, a booster slot or a print sheet naming other sets'
#: printings.
LISTING_SECTIONS: frozenset[str] = frozenset({
    "cards", "special slot", "precon product", "borderless", "etched", "showcase",
    "full art", "extended art", "alternate art", "retro frame", "buy a box", "promo",
    "prerelease promo", "bundle", "box topper", "jumpstart", "rebalanced", "eternal",
    "conjured", "scheme", "printsheets",
})

#: The section listing Alchemy's rebalanced cards: an Arena printing whatever
#: the edition's type.
REBALANCED_SECTION = "rebalanced"

#: Forge's ``CardEdition.Reader.CARD_PATTERN``: collector number, rarity,
#: name, artist, extra parameters; the name is group 3 here.
_CARD_LINE = re.compile(
    r"(?:^(.?[0-9A-Z-]+\S*[A-Z]*)\s)?(?:([SCURML])\s)?([^@$]+)(?: @([^$]*))?(?: \$\{(.+)\})?$")

#: The prefix Forge names every Alchemy rebalanced card with (``A-Goldspan
#: Dragon``), folded: such a card is excluded whether or not an edition lists it.
REBALANCED_PREFIX = "a-"

#: A script segment whose ApiType is ``MakeCard``: ``SP$``, ``AB$`` or ``DB$``
#: (on any line, an SVar's included) followed by the API's name. A label naming
#: it (``Execute$ TrigMakeCard``, ``SubAbility$ DBMakeCard``) is no use of it.
_MAKE_CARD = re.compile(r"\b(?:SP|AB|DB)\$\s*MakeCard\b")

#: How Forge joins a split card's faces into its one name.
_SPLIT_SEPARATOR = " // "


def card_key(name: str) -> str:
    """The spelling a card is compared in: its first face, folded
    (:func:`fold_card_name`), as a script's first ``Name:`` line, a converted
    card's ``name:`` and its sidecar's ``card`` name it; an edition lists a
    split card by its combined name (``Fire // Ice``)."""
    return fold_card_name(name.split(_SPLIT_SEPARATOR, 1)[0].strip())


def makes_cards(script_text: str) -> bool:
    """Whether a Forge card script uses the ``MakeCard`` API anywhere."""
    return _MAKE_CARD.search(script_text) is not None


@dataclass(frozen=True, slots=True)
class Edition:
    """One edition file: its ``Type`` as Forge's enum names it (upper case)
    and every ``(section, card name)`` its listing sections hold, in file
    order."""

    type: str
    listings: tuple[tuple[str, str], ...]

    def dealt(self, section: str) -> bool:
        """Whether a listing in ``section`` is a printing a sealed pool can deal."""
        return self.type not in EXCLUDED_EDITION_TYPES and section != REBALANCED_SECTION


def parse_edition(text: str) -> Edition:
    """An edition file's text, read as Forge's ``FileSection.parseSections``
    splits it: trimmed lines, ``#`` comments and blank lines skipped, a
    ``[name]`` line opening a section."""
    reader = _EditionReader()
    for raw in text.splitlines():
        reader.read(raw.strip())
    return Edition(reader.edition_type, tuple(reader.listings))


class _EditionReader:
    """:func:`parse_edition`'s state: the section open, the ``Type`` read so
    far and the listings, in file order."""

    def __init__(self) -> None:
        self.edition_type = ""
        self.listings: list[tuple[str, str]] = []
        self.section: str | None = None

    def read(self, line: str) -> None:
        """One trimmed line."""
        if not line or line.startswith("#"):
            return
        if line.startswith("[") and line.endswith("]"):
            self.section = line[1:-1]
        elif self.section == "metadata":
            self._read_metadata(line)
        elif self.section in LISTING_SECTIONS:
            self._read_listing(line)

    def _read_metadata(self, line: str) -> None:
        key, _, value = line.partition("=")
        if key.strip().lower() == "type":
            self.edition_type = value.strip().upper()

    def _read_listing(self, line: str) -> None:
        matched = _CARD_LINE.fullmatch(line)
        if matched is not None:
            self.listings.append((self.section, matched[3].strip()))


#: The source trees whose scripts are cards a pool could deal, or altered
#: copies of them; a token script is neither.
_CARD_TREES = frozenset({SourceTree.CARDSFOLDER, SourceTree.ALTERED_CARD_SCRIPTS})


@dataclass(frozen=True, slots=True)
class ExcludedCards:
    """The excluded cards: ``names``, by :func:`card_key`, the ones the
    editions list only where no pool deals them and the ones whose script
    makes cards; and every card named with :data:`REBALANCED_PREFIX`."""

    names: frozenset[str] = frozenset()

    @classmethod
    def of(cls, editions: Iterable[Edition], scripts: Iterable[str] = ()) -> ExcludedCards:
        """The cards every listing of which is an online, Un-set or Vanguard
        edition's, or a rebalanced section's, a promo edition's listings left
        out; and the cards of ``scripts`` (Forge card scripts' text) that make
        cards, named by their first ``Name:`` line."""
        listed: set[str] = set()
        dealt: set[str] = set()
        for edition in editions:
            if edition.type != PROMO_TYPE:
                _add_listings(edition, listed, dealt)
        return cls(frozenset((listed - dealt) | _making_cards(scripts)))

    def excludes(self, name: str) -> bool:
        """Whether the card named ``name`` (any case, a split card by either
        spelling) is excluded."""
        key = card_key(name)
        return key in self.names or key.startswith(REBALANCED_PREFIX)

    def excludes_script(self, script_file: str, card: str | None) -> bool:
        """Whether ``script_file``, whose sidecar names ``card``, is an excluded
        card's script or an altered copy of one (named ``<source> Altered
        <digest>``, :func:`altered_card_source`). A token script, or a script
        with no sidecar (``card`` None), is no card's."""
        tree = split_script_file(script_file)[0]
        if card is None or tree not in _CARD_TREES:
            return False
        if tree == SourceTree.ALTERED_CARD_SCRIPTS:
            card = altered_card_source(card)
        return card is not None and self.excludes(card)

    @property
    def digest(self) -> str:
        """sha256 over the sorted excluded names and the rebalanced prefix: what
        a corpus manifest records of the exclusion it was built under."""
        return canonical_sha256({"names": sorted(self.names), "prefix": REBALANCED_PREFIX})

    def __len__(self) -> int:
        return len(self.names)


def _add_listings(edition: Edition, listed: set[str], dealt: set[str]) -> None:
    """Add every card ``edition`` lists to ``listed``, and those a pool can
    deal it in to ``dealt``."""
    for section, name in edition.listings:
        key = card_key(name)
        listed.add(key)
        if edition.dealt(section):
            dealt.add(key)


def _making_cards(scripts: Iterable[str]) -> set[str]:
    """The cards of ``scripts`` that make cards, by their first ``Name:`` line."""
    return {card_key(name) for text in scripts if makes_cards(text)
            if (name := script_card_name(text.splitlines())) is not None}
