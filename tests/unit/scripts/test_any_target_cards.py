"""``scripts/any_target_cards.py``: the any-target coverage round's card list,
left without the cards no sealed pool deals."""

from __future__ import annotations

from pathlib import Path

import any_target_cards

from tests.unit.effects.file_builders import write_edition, write_rebalanced_edition

_PING = "A:AB$ DealDamage | Cost$ T | ValidTgts$ Any | NumDmg$ 1"


def _card(trees: tuple[Path, Path], stem: str, name: str, *extra: str) -> None:
    """The card's Forge script and its converted file, in the ``(forge,
    converted)`` ``trees``."""
    forge, converted = trees
    script = "".join(f"{line}\n" for line in (f"Name:{name}", _PING, *extra))
    scripts = ((forge, script), (converted, f"name: {name.lower()}\n"))
    for folder, text in scripts:
        path = folder / stem[0] / f"{stem}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_a_card_no_sealed_pool_deals_is_left_out_of_the_list(tmp_path):
    forge, converted, editions = tmp_path / "forge", tmp_path / "converted", tmp_path / "editions"
    trees = (forge, converted)
    _card(trees, "prodigal_pyromancer", "Prodigal Pyromancer")
    _card(trees, "a_pyre_sledge_arsonist", "A-Pyre-Sledge Arsonist")
    _card(trees, "conjurer", "Conjurer", "SVar:DBConjure:DB$ MakeCard | Name$ Bolt")
    write_edition(editions, "Magic 2010", "Core", "Prodigal Pyromancer", "Conjurer")
    write_rebalanced_edition(editions, "Streets", "Expansion", "A-Pyre-Sledge Arsonist")
    output = tmp_path / "run" / "any-target-cards.txt"

    assert any_target_cards.main([
        "--forge-cards-path", str(forge), "--cards-folder", str(converted),
        "--forge-editions-path", str(editions), "--output", str(output)]) == 0

    assert output.read_text(encoding="utf-8").splitlines() == ["prodigal pyromancer"]
