"""The entries of ``sealed.domain`` and what each shows the rest of the code.

An entry is one concept of the game or the pipeline: a package with private
modules or a single module, whose ``__all__`` lists the names the rest of the
code uses. This file keeps it that way by parsing the source tree
(``boundary_checks``), and keeps the layer at the bottom: it imports no other
layer of ``sealed``. An entry's own test folder,
``tests/unit/sealed/domain/<entry>/``, is the one place that may reach its
private modules.
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_PREFIX = "sealed.domain"

#: Each entry's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "card_embedding_layout": {
        "COLORLESS_PIP", "COLOR_FLAGS", "COLOR_PIPS", "FEATURE_COUNT", "GENERIC",
        "IS_COLORLESS", "IS_LAND", "LOYALTY", "MANA_PRODUCED", "MANA_VALUE", "PADDING",
        "POWER", "PRODUCES_COLORLESS", "PRODUCES_COLORS", "TOUGHNESS", "X_COUNT",
        "card_colors", "is_land_embedding", "pooled_vector_dim", "total_dim",
    },
    "card_encoder": {
        "LABEL_HEAD_NAMES", "CardEncoder", "SealedEncoderConfig", "SealedEncoderModel",
        "parse_deterministic_features",
    },
    "collection_settings": {
        "DIRECTED_RULE_PROBABILITY_PREFIX", "CollectionCaps", "DirectedForkNeeds",
        "DirectedRuleNeed", "directed_fork_probability",
    },
    "deck": {"BASIC_LAND_NAMES", "Deck", "GeneratedDeck", "SealedPool", "compute_basic_lands"},
    "deck_picker": {
        "DeckPicker", "DeckPickerConfig", "PickerArchitectureError", "pick_walk",
        "walk_pick_indices",
    },
    "deck_scorer": {"SAB", "DeckScorer", "ScorerConfig"},
    "deck_search": {
        "COLOR_PAIRS_STRATEGY", "NONLAND_DECK_SIZE", "DeckSearch", "DeckSearchSettings",
    },
    "match": {
        "CardsPlayedRow", "MatchOutcome", "PlaytestOutcome", "PlaytestResults", "Side",
        "aggregate_results", "match_winner",
    },
}

#: The entries that load no torch: the corpus readers, the worker launch and the
#: ``effects`` collectors import them alone.
_TORCH_FREE: tuple[str, ...] = ("collection_settings", "deck", "match")

#: The entries a file may import whole: the probe scripts read the slot constants
#: as ``layout.POWER``.
_WHOLE_MODULES = frozenset({"card_embedding_layout"})

_LAYER = BoundedFolder(_PREFIX, _INTERFACES, _WHOLE_MODULES)

#: The one adapter the domain reads through: the converted card format's parser,
#: which ``price_predictor`` keeps in its infrastructure.
_CONVERTED_CARD_PARSER = "price_predictor.infrastructure.converted_card_parser"


def test_the_folder_holds_only_the_declared_entries():
    assert _LAYER.entries() == set(_INTERFACES)
    assert _LAYER.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize("entry", sorted(_INTERFACES))
def test_each_entry_declares_the_interface_listed_here(entry):
    assert _LAYER.declared_interface(entry) == _INTERFACES[entry]


def test_code_outside_an_entry_uses_only_its_interface():
    violations = _LAYER.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


def _outside_the_domain(module: str) -> bool:
    if module.split(".")[0] in ("draft", "effects", "scripts"):
        return True
    return module.startswith(("sealed.application", "sealed.infrastructure"))


def test_the_domain_imports_no_other_layer():
    violations = import_violations(_LAYER.all_files(), _outside_the_domain)
    assert not violations, report("sealed.domain may not import:", violations)


def test_only_two_modules_read_through_the_converted_card_parser():
    adapters = import_violations(
        _LAYER.all_files(), lambda module: module.startswith("price_predictor.infrastructure"),
    )
    assert [line.partition(":")[0] for line in adapters] == [
        "src/sealed/domain/card_encoder/_deterministic_features.py",
        "src/sealed/domain/deck/_manabase.py",
    ]
    assert all(line.endswith(f" imports {_CONVERTED_CARD_PARSER}") for line in adapters)


@pytest.fixture(scope="module")
def torch_free_verdicts() -> dict[str, str]:
    return torch_verdicts([f"{_PREFIX}.{entry}" for entry in _TORCH_FREE])


@pytest.mark.parametrize("entry", _TORCH_FREE)
def test_a_torch_free_entry_loads_no_torch(entry, torch_free_verdicts):
    assert not torch_free_verdicts[f"{_PREFIX}.{entry}"]
