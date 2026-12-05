"""The collector's guard against altered cards printing a held-out text is a
refusal: no converted card tree to check against, or an altered card with no
sidecar to read, stops the run."""

from __future__ import annotations

import pytest

from effects.application.collect_altered_cards import (
    CollectAlteredCardsConfig,
    CollectorAbort,
    GeneratedAlteredCard,
    _keep_unheld,
    drop_held_out_altered_cards,
)
from effects.domain.split import HoldoutRule
from tests.unit.effects.application.test_collect_altered_cards_held_out import (
    TestNoAlteredCardPrintsAHeldOutText as Printing,
)


def _bare_altered_card(tmp_path, name: str) -> GeneratedAlteredCard:
    path = tmp_path / f"{name}.txt"
    path.write_text(f"Name:{name}\n", encoding="utf-8")
    return GeneratedAlteredCard(name=name, source_card="x", path=path, perturbation="numeric")


def test_an_altered_card_with_no_sidecar_is_an_error_naming_it(tmp_path, caplog):
    held = Printing()._holdout()
    bare = _bare_altered_card(tmp_path, "bare_altered_9")

    with pytest.raises(CollectorAbort):
        drop_held_out_altered_cards([bare], held)

    assert "bare_altered_9" in caplog.text


def test_no_converted_card_tree_is_an_error_not_a_warning(tmp_path, caplog):
    altered_cards = tmp_path / "altered-card-scripts"
    altered_cards.mkdir()
    config = CollectAlteredCardsConfig(
        effect_records=tmp_path / "records", altered_card_scripts=altered_cards,
        cards_folders=(tmp_path / "missing" / "cardsfolder",), holdout=HoldoutRule(),
    )

    with pytest.raises(CollectorAbort):
        _keep_unheld(config, [_bare_altered_card(altered_cards, "any_altered_1")])

    assert "converted card tree" in caplog.text
