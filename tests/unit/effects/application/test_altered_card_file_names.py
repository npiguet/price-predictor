"""One file-name rule for an altered-card script (16.3).

The Python writer (``write_altered_card``), the Python reader (the altered-card-tree
``ConvertedCardLocator``) and the Java collector's key
(``CardFilenames.alteredCardScriptFile``) name an altered card by ``sanitize(name)``
alone: unlike an ordinary rebalanced card, an altered card of ``A-Acererak the
Archlich`` is NOT given the literal ``a-`` stem, because the writer never did.
``CardFilenamesTest.alteredCardFileStemsMatchThePythonTable`` carries this same
table. An altered card is never a split ``//`` card: a multi-faced source is not
eligible, so no ``//`` row exists.
"""

from __future__ import annotations

import pytest

from effects.application.collect_altered_cards import write_altered_card
from effects.domain.altered_card_scripts import altered_card_digest, altered_card_name
from price_predictor.infrastructure.card_filenames import sanitize_card_name
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator

#: (altered-card name, expected file stem): literal, and the same in Java.
ALTERED_CARD_FILE_STEMS = [
    ("A-Acererak the Archlich Altered 1a2b3c4d",
     "a_acererak_the_archlich_altered_1a2b3c4d"),
    ("Ajani's Pridemate Altered 0badf00d", "ajanis_pridemate_altered_0badf00d"),
    ("Borborygmos, Enraged Altered 12345678",
     "borborygmos_enraged_altered_12345678"),
    ("Lim-Dûl's Vault Altered deadbeef", "lim_duls_vault_altered_deadbeef"),
    ("Serra Angel Altered 00ff00ff", "serra_angel_altered_00ff00ff"),
]


@pytest.mark.parametrize(("name", "stem"), ALTERED_CARD_FILE_STEMS)
def test_the_writer_names_an_altered_card_by_its_sanitized_name(name, stem):
    assert sanitize_card_name(name) == stem


@pytest.mark.parametrize(("name", "stem"), ALTERED_CARD_FILE_STEMS)
def test_the_reader_finds_the_file_the_writer_names(tmp_path, name, stem):
    (tmp_path / f"{stem}.txt").write_text("name:x\n", encoding="utf-8")
    locator = ConvertedCardLocator(tmp_path, tree="altered-card-scripts")
    assert locator.script_file(name) == f"altered-card-scripts/{stem}.txt"


def test_an_altered_card_of_a_rebalanced_card_is_written_and_read_under_one_name(tmp_path):
    lines = ["Name:A-Acererak the Archlich", "ManaCost:2 B", "Types:Legendary Creature"]
    written = write_altered_card(tmp_path, "A-Acererak the Archlich", lines, "changed")
    digest = altered_card_digest(lines)
    expected = sanitize_card_name(altered_card_name("A-Acererak the Archlich", digest))
    assert written.path.name == f"{expected}.txt"
    assert expected.startswith("a_acererak")
    locator = ConvertedCardLocator(tmp_path, tree="altered-card-scripts")
    assert locator.script_file(written.name) == f"altered-card-scripts/{expected}.txt"
