"""What the packages see of ``cards``: its entries by layer, each with its
interface, and which way the layers import.

``cards.domain`` is the one layer of another package a domain may import
(``tests/unit/sealed/test_domain_boundaries.py``)."""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_DOMAIN = BoundedFolder("cards.domain", {
    "card_taxonomy": {
        "CARD_TYPES", "KNOWN_CARD_TYPES", "KNOWN_SUPERTYPES", "LAYOUTS", "RARITIES",
        "SUPERTYPES", "VALID_LAYOUTS", "VALID_RARITIES",
    },
    "converted_card": {
        "MANA_BRACE_RE", "Card", "ConvertedCardText", "ForgeCardScript", "convert_mana_cost",
        "is_variable_stat", "parse_combat_stat", "parse_converted_text",
        "parse_mana_production",
    },
    "mana_cost": {"WUBRG", "ManaCost", "cost_colours", "mana_cost_symbols"},
    "printing_data": {"RECOGNIZED_FORMATS", "PrintingData"},
    "tokenizer": {
        "MtgTokenizer", "extract_card_name", "keyword_token_form", "multi_word_keywords",
    },
})
_APPLICATION = BoundedFolder("cards.application", {
    "build_vocabulary": {"MULTI_WORD_KEYWORDS", "build_vocabulary", "truncate_to_target_size"},
    "conversion_check": {"check_all", "format_report"},
})
_INFRASTRUCTURE = BoundedFolder("cards.infrastructure", {
    "card_filenames": {"sanitize_card_name"},
    "converted_card_files": {"parse_converted_cards", "parse_converted_file"},
    "vocabulary_file": {
        "load_tokenizer", "load_vocabulary", "save_vocabulary", "vocabulary_of",
    },
})

_LAYERS = (_DOMAIN, _APPLICATION, _INFRASTRUCTURE)
_ENTRIES = [(layer, entry) for layer in _LAYERS for entry in sorted(layer.interfaces)]


def _name(value: BoundedFolder | str) -> str:
    return value.prefix if isinstance(value, BoundedFolder) else value


@pytest.mark.parametrize("layer", _LAYERS, ids=_name)
def test_a_layer_holds_only_the_declared_entries(layer):
    assert layer.entries() == set(layer.interfaces)
    assert layer.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize(("layer", "entry"), _ENTRIES, ids=_name)
def test_each_entry_declares_the_interface_listed_here(layer, entry):
    assert layer.declared_interface(entry) == layer.interfaces[entry]


@pytest.mark.parametrize("layer", _LAYERS, ids=_name)
def test_code_outside_an_entry_uses_only_its_interface(layer):
    violations = layer.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


@pytest.mark.parametrize("layer", _LAYERS, ids=_name)
def test_a_layer_imports_only_the_domain_and_itself(layer):
    allowed = (_DOMAIN.prefix, layer.prefix)
    violations = import_violations(
        layer.all_files(),
        lambda module: module.startswith("cards.") and not module.startswith(allowed),
    )
    assert not violations, report(f"{layer.prefix} may not import:", violations)


def test_cards_load_no_torch():
    modules = [f"{layer.prefix}.{entry}" for layer, entry in _ENTRIES]
    assert torch_verdicts(modules) == dict.fromkeys(modules, "")
