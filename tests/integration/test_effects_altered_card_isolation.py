"""Altered-card scripts Forge can read, and only on the script surface.

An altered-card deck is made of cards nobody printed, so an altered-card run that appended
to ``match-outcomes.txt`` would put synthetic cards into the scorer's training
data. Altered-card rounds play through the same records-only worker as coverage
rounds, so ``test_effects_coverage_isolation.py`` is the check that no sealed
file is ever constructed; this module checks what is particular to altered cards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from effects.application.collect_altered_cards import BarredSources, generate_altered_cards
from effects.infrastructure.one_shot_workers import write_altered_card_sidecars
from effects.infrastructure.sidecar_io import read_sidecar, sidecar_path_for
from tests.integration.conftest import require_jar

pytestmark = pytest.mark.integration

_BOLT = (
    "Name:Test Bolt\nManaCost:R\nTypes:Instant\n"
    "A:SP$ DealDamage | Cost$ R | ValidTgts$ Any | NumDmg$ 3 | "
    "SpellDescription$ CARDNAME deals 3 damage to any target.\n"
    "Oracle:Test Bolt deals 3 damage to any target.\n"
)


def _unstage(tmp_path: Path) -> None:
    """Take this test's altered cards back out of Forge's custom-cards directory.

    The sidecar pass stages its tree into Forge's one shared custom-cards
    directory, and a script left there is loaded by every later worker JVM,
    collection runs included. Staging an empty tree clears what the last
    staging listed and adds nothing."""
    empty = tmp_path / "no-altered-cards"
    empty.mkdir()
    write_altered_card_sidecars(empty)


def test_generated_altered_cards_are_scripts_forge_can_read(tmp_path: Path) -> None:
    """An altered card that Forge cannot load never reaches a game, which would make
    the whole stage silently produce nothing."""
    source = tmp_path / "cards"
    source.mkdir()
    (source / "test_bolt.txt").write_text(_BOLT, encoding="utf-8")

    altered_cards = generate_altered_cards(
        source, tmp_path / "altered-cards", BarredSources(frozenset()),
    )
    assert altered_cards, "no altered card was generated from a perturbable script"

    for altered_card in altered_cards:
        text = altered_card.path.read_text(encoding="utf-8")
        # Forge's script grammar: a Name line, a Types line, and Key$ Value
        # parameters separated by pipes.
        assert text.startswith("Name:")
        assert "Types:" in text
        assert "SP$ DealDamage" in text
        assert "NumDmg$" in text


def test_an_altered_card_tree_holds_no_converted_text(tmp_path: Path) -> None:
    """Altered cards exist on the script surface only (FR-056)."""
    source = tmp_path / "cards"
    source.mkdir()
    (source / "test_bolt.txt").write_text(_BOLT, encoding="utf-8")
    output = tmp_path / "altered-cards"

    generate_altered_cards(source, output, BarredSources(frozenset()))

    for path in output.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        # A converted file starts with "name: " (lowercased); a Forge script
        # starts with "Name:".
        assert not text.startswith("name: ")


def test_every_altered_card_script_gets_a_sidecar(tmp_path: Path) -> None:
    """FR-056's other half. Without a sidecar an altered card's records name a key
    the reader cannot resolve, and the join fails loudly on a corpus that is in
    fact correct — so the sidecar pass runs before the first game."""
    require_jar()
    source = tmp_path / "cards"
    source.mkdir()
    (source / "test_bolt.txt").write_text(_BOLT, encoding="utf-8")
    output = tmp_path / "altered-cards"

    altered_cards = generate_altered_cards(
        source, output, BarredSources(frozenset()),
    )
    assert altered_cards

    try:
        code = write_altered_card_sidecars(output)
    finally:
        _unstage(tmp_path)
    assert code == 0, "AlteredCardSidecarMain failed"

    for altered_card in altered_cards:
        sidecar_path = sidecar_path_for(altered_card.path)
        assert sidecar_path.exists(), f"no sidecar for {altered_card.name}"
        sidecar = read_sidecar(sidecar_path)
        # The key the runtime writes is the path the reader resolves.
        assert sidecar.script_file == (
            f"altered-card-scripts/{altered_card.path.name}"
        )
        assert sidecar.lines, "a perturbed ability line produced no sidecar row"
