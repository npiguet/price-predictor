"""Which cards no sealed pool deals: Forge prints them only in online or Un-set
editions (``card_printings``)."""

from __future__ import annotations

import re

import pytest

from effects.domain.card_printings import (
    EXCLUDED_EDITION_TYPES,
    LISTING_SECTIONS,
    NOT_SEALED_LEGAL_TYPES,
    ExcludedCards,
    card_key,
    makes_cards,
    parse_edition,
)
from tests.unit.forge_sources import FORGE, connector_source, forge_source


def _edition(edition_type: str, *cards: str, section: str = "cards") -> str:
    rows = "".join(f"{n} C {card} @Artist\n" for n, card in enumerate(cards, start=1))
    return (f"[metadata]\nCode=X\nName=Test\nType={edition_type}\n\n"
            f"[{section}]\n{rows}")


def _excluded(*editions: str) -> ExcludedCards:
    return ExcludedCards.of(parse_edition(text) for text in editions)


def test_an_edition_reads_its_type_and_the_cards_its_sections_list():
    edition = parse_edition(
        "[metadata]\nCode=YDMU\nType=Online\nBooster=1 Common\n\n"
        "[cards]\n1 U Benalish Knight-Counselor @Paolo Parente\n# a comment\n"
        "2 R Priest of Possibility\n\n"
        "[rebalanced]\nA-1 U A-Pyre-Sledge Arsonist @Kekai Kotaki\n\n"
        "[tokens]\nb_1_1_soldier\n\n[other]\nNot A Card\n\n"
        "[special guests]\n1 Bone Miser|SPG\n")
    assert edition.type == "ONLINE"
    assert edition.listings == (
        ("cards", "Benalish Knight-Counselor"), ("cards", "Priest of Possibility"),
        ("rebalanced", "A-Pyre-Sledge Arsonist"))


def test_a_card_only_online_or_un_set_editions_list_is_excluded():
    excluded = _excluded(_edition("Online", "Oracle of the Alpha"),
                         _edition("Funny", "Mox Lotus"),
                         _edition("Expansion", "Grizzly Bears"))
    assert excluded.excludes("Oracle of the Alpha")
    assert excluded.excludes("mox lotus")
    assert not excluded.excludes("Grizzly Bears")


def test_a_card_any_other_edition_lists_is_not_excluded():
    # Masters Edition (Online) reprints a paper card: the paper printing deals it.
    excluded = _excluded(_edition("Online", "Lightning Bolt"),
                         _edition("Core", "Lightning Bolt"))
    assert not excluded.excludes("Lightning Bolt")


def test_a_promo_reprint_alone_keeps_no_card_in():
    """Booster Tutor: Unhinged and Unsanctioned (Funny), and Arena League 2004
    (Promo), which is not judged at all."""
    excluded = _excluded(_edition("Funny", "Booster Tutor"),
                         _edition("Promo", "Booster Tutor", "Only A Promo"),
                         _edition("Expansion", "Lightning Bolt"),
                         _edition("Promo", "Lightning Bolt"))
    assert excluded.excludes("Booster Tutor")
    assert not excluded.excludes("Lightning Bolt")
    assert not excluded.excludes("Only A Promo")


def test_a_card_no_edition_lists_is_not_excluded():
    assert not _excluded(_edition("Online", "Oracle of the Alpha")).excludes("Unlisted Card")


def test_a_rebalanced_listing_is_digital_whatever_its_edition_s_type():
    """Alchemy's rebalanced (A-) cards are listed in the paper set's
    ``[rebalanced]`` section; they exist on Arena alone."""
    excluded = _excluded(
        _edition("Expansion", "A-Pyre-Sledge Arsonist", section="rebalanced"),
        _edition("Expansion", "Pyre-Sledge Arsonist"))
    assert excluded.excludes("A-Pyre-Sledge Arsonist")
    assert not excluded.excludes("Pyre-Sledge Arsonist")


def test_an_alchemy_rebalanced_card_is_excluded_though_no_edition_lists_it():
    """Forge names every rebalanced card ``A-<card>``; some (A-Goldspan Dragon)
    no edition lists."""
    excluded = _excluded(_edition("Expansion", "Goldspan Dragon"))
    assert excluded.excludes("A-Goldspan Dragon")
    assert excluded.excludes("a-the meathook massacre")
    assert not excluded.excludes("Goldspan Dragon")
    assert not excluded.excludes("A Golden Opportunity")


def test_a_split_card_is_keyed_by_its_first_face_as_a_script_names_it():
    excluded = _excluded(_edition("Online", "Fire // Ice"))
    assert card_key("Fire // Ice") == card_key("FIRE") == "fire"
    assert excluded.excludes("Fire")


def test_the_digest_follows_the_excluded_set_alone():
    one = _excluded(_edition("Online", "A", "B"), _edition("Expansion", "C"))
    other = _excluded(_edition("Funny", "B"), _edition("Online", "A"))
    assert one.digest == other.digest
    assert one.digest != _excluded(_edition("Online", "A")).digest
    assert len(one) == 2


def test_the_excluded_types_are_the_connector_s_unsealed_types_and_other():
    """``BoosterTemplates.NOT_SEALED_LEGAL_TYPES`` keeps Online and Funny
    editions out of every sealed pool; the corpus adds Other (Vanguard)."""
    source = connector_source("BoosterTemplates.java")
    declared = re.search(r"NOT_SEALED_LEGAL_TYPES\s*=\s*EnumSet\.of\(([^)]*)\)", source)
    assert declared is not None
    names = {part.strip().removeprefix("CardEdition.Type.") for part in declared[1].split(",")}
    assert names == NOT_SEALED_LEGAL_TYPES
    assert EXCLUDED_EDITION_TYPES == NOT_SEALED_LEGAL_TYPES | {"OTHER"}


def test_a_card_only_other_editions_list_is_excluded():
    """Forge's two Other editions are Vanguard's (Magic Online Avatars,
    Vanguard Series)."""
    excluded = _excluded(_edition("Other", "Maelstrom Archangel Avatar"),
                         _edition("Other", "Gerrard"), _edition("Core", "Gerrard"))
    assert excluded.excludes("Maelstrom Archangel Avatar")
    assert not excluded.excludes("Gerrard")


def test_the_listing_sections_are_forge_s_collector_number_sections():
    path = forge_source(FORGE / "forge-core" / "src" / "main" / "java" / "forge" / "card"
                        / "CardEdition.java")
    source = path.read_text(encoding="utf-8")
    body = source.split("enum EditionSectionWithCollectorNumbers", 1)[1].split(";", 1)[0]
    assert set(re.findall(r'[A-Z_]+\("([a-z ]+)"\)', body)) == LISTING_SECTIONS


@pytest.mark.parametrize("line, name", [
    ("1 C Grizzly Bears @Jeff A. Menges", "Grizzly Bears"),
    ("12a R Fire // Ice @David Martin", "Fire // Ice"),
    ("A-118 U A-Pyre-Sledge Arsonist @Kekai Kotaki", "A-Pyre-Sledge Arsonist"),
    ("★7 S Lightning Bolt", "Lightning Bolt"),
    ('7 M Card Name @Artist ${"flavorName": "Other"}', "Card Name"),
])
def test_a_card_line_reads_its_name_as_forge_s_pattern_does(line, name):
    edition = parse_edition(f"[metadata]\nType=Core\n[cards]\n{line}\n")
    assert edition.listings == (("cards", name),)


@pytest.mark.parametrize("script, making", [
    ("A:SP$ MakeCard | Name$ Emerald | Zone$ Hand", True),
    ("A:AB$ MakeCard | Cost$ T | Spellbook$ A,B", True),
    ("SVar:DBConjure:DB$ MakeCard | Defined$ You | Name$ Utility Knife", True),
    ("T:Mode$ ChangesZone | Execute$ TrigMakeCard\nSVar:TrigMakeCard:DB$Token | X$ 1", False),
    ("A:AB$ Animate | SubAbility$ DBMakeCard\nSVar:DBMakeCard:DB$ Draw", False),
    ("A:SP$ Token | TokenScript$ c_a_treasure_sac", False),
])
def test_a_script_makes_cards_through_the_make_card_api_alone(script, making):
    assert makes_cards(script) is making


def test_a_card_whose_script_makes_cards_is_excluded_whatever_its_editions():
    excluded = ExcludedCards.of(
        [parse_edition(_edition("Core", "Emerald Collector", "Grizzly Bears"))],
        ["Name:Emerald Collector\nT:Mode$ Attacks | Execute$ TrigConjure\n"
         "SVar:TrigConjure:DB$ MakeCard | Name$ Emerald\n",
         "Name:Grizzly Bears\nPT:2/2\n"])
    assert excluded.excludes("Emerald Collector")
    assert not excluded.excludes("Grizzly Bears")
    assert excluded.digest != ExcludedCards.of(
        [parse_edition(_edition("Core", "Emerald Collector"))]).digest
