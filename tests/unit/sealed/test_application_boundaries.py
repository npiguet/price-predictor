"""The entries of ``sealed.application`` and what each shows the rest of the code.

An entry is what one command, or several, do: a package with private modules or
a single module, whose ``__all__`` lists the names the rest of the code uses.
This file keeps it that way by parsing the source tree (``boundary_checks``):
code outside an entry imports only those names, from the entry itself; a string
naming an attribute of one, as a ``monkeypatch`` target does, names one of them
too; and the entries that need no torch load none. An entry's own test folder,
``tests/unit/sealed/application/<entry>/``, is the one place that may reach its
private modules.
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_PREFIX = "sealed.application"

#: Each entry's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "analyze_generated_decks": {"analyze_decks"},
    "build_vocab": {"BuildVocabConfig", "EmptyCardsFolderError", "run"},
    "card_embedding_probes": {
        "ALPHA_GRID", "AlphaSearch", "LabelProbe", "ProbeConfig", "ProbeSet",
        "build_label_table", "choose_alpha", "fit_probes", "label_effective_n", "label_weight",
        "pearson", "r_squared", "ridge_solve", "to_logit",
    },
    "deck_building": {"Builder", "format_decks_for_display", "generate_decks", "score_decks"},
    "encode_cards": {"encode_cards"},
    "match_outcomes": {"MatchOutcomeSupervisor", "MatchRunOptions"},
    "playtest_scorer": {"ScorerPlaytestConfig", "run_scorer_playtest"},
    "train_encoder": {"PreFlightError", "TrainEncoderConfig", "train_encoder"},
    "train_picker": {"TrainPickerConfig", "train_picker"},
    "train_scorer": {"TrainScorerConfig", "train_scorer"},
    "winnability_labels": {
        "COUNTER_COLUMNS", "LABEL_NAMES", "WinnabilityLabelTable", "load_labels",
        "require_label_columns", "require_label_file", "split_cards",
    },
}

#: The entries that load no torch: a script that only reads labels imports one alone.
_TORCH_FREE = ("winnability_labels",)

_LAYER = BoundedFolder(_PREFIX, _INTERFACES)


def test_the_folder_holds_only_the_declared_entries():
    assert _LAYER.entries() == set(_INTERFACES)
    assert _LAYER.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize("entry", sorted(_INTERFACES))
def test_each_entry_declares_the_interface_listed_here(entry):
    assert _LAYER.declared_interface(entry) == _INTERFACES[entry]


def test_code_outside_an_entry_uses_only_its_interface():
    violations = _LAYER.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


def _above_or_beside(module: str) -> bool:
    """Whether ``module`` is a layer or a package the application may not import:
    the command line that composes it, or the packages built on ``sealed``."""
    return (
        module.startswith("sealed.infrastructure.command_line")
        or module.split(".")[0] in ("draft", "effects", "scripts")
    )


def test_the_application_imports_the_adapters_and_never_the_command_line():
    """It uses the packages of ``sealed.infrastructure`` directly, through their
    interfaces (``test_infrastructure_boundaries.py``): no port is declared for them."""
    violations = import_violations(_LAYER.all_files(), _above_or_beside)
    assert not violations, report("sealed.application may not import:", violations)


@pytest.fixture(scope="module")
def torch_free_verdicts() -> dict[str, str]:
    return torch_verdicts([f"{_PREFIX}.{entry}" for entry in _TORCH_FREE])


@pytest.mark.parametrize("entry", _TORCH_FREE)
def test_a_torch_free_entry_loads_no_torch(entry, torch_free_verdicts):
    assert not torch_free_verdicts[f"{_PREFIX}.{entry}"]
