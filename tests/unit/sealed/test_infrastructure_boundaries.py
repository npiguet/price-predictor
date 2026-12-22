"""The packages of ``sealed.infrastructure`` and what each shows the rest of
the code.

Each package hides one piece of knowledge behind the names its ``__all__``
lists. This file keeps it that way by parsing the source tree (no import of
the code under test, so no torch): code outside a package imports only those
names, from the package itself and never from one of its private modules;
a string naming a package's attribute, as a ``monkeypatch`` target does, names
one of them too; the packages import each other only along the directions
declared here; and the packages a torch-free process imports load no torch.
A package's own test folder, ``tests/unit/sealed/infrastructure/<package>/``,
is the one place that may reach its private modules.
"""

from __future__ import annotations

import pytest

from tests.unit.sealed.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_PREFIX = "sealed.infrastructure"

#: Each package's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "card_files": {"CardEmbeddingTable", "ConvertedCards"},
    "checkpoints": {
        "RunCheckpoints", "TrainingCheckpoint", "load_card_encoder", "load_picker",
        "load_scorer", "load_training_checkpoint", "save_sealed_encoder",
    },
    "collection_flags": {"add_collection_flags", "collection_caps", "directed_fork_needs"},
    "command_line": {"build_parser", "main"},
    "corpus_files": {
        "GeneratedDecksWriter", "deck_label", "iter_cards_played", "iter_match_outcomes",
        "read_generated_decks", "read_pools",
    },
    "forge_workers": {
        "PlaytestConnector", "WorkerDecks", "WorkerLaunch", "dropped_events_report",
    },
    "scorer_training_examples": {
        "EmbeddingTable", "TrainingBatch", "build_training_examples", "example_loader",
    },
    "trainer_resume": {"ResumableFlags", "ResumeRefused", "Resumed", "recorded_config"},
}

#: The sibling packages each package may import. ``command_line`` is the
#: composition root and the only one that may import ``sealed.application``;
#: every other package imports ``sealed.domain`` and ``price_predictor`` only.
_MAY_IMPORT: dict[str, set[str]] = {
    "card_files": set(),
    "checkpoints": {"trainer_resume"},
    "collection_flags": set(),
    "command_line": set(_INTERFACES) - {"command_line"},
    "corpus_files": set(),
    "forge_workers": set(),
    "scorer_training_examples": {"card_files", "corpus_files"},
    "trainer_resume": set(),
}

#: The packages that load no torch: a process that only reads a corpus file,
#: parses the collection flags or starts a worker imports them alone.
_TORCH_FREE = ("card_files", "collection_flags", "corpus_files", "forge_workers", "trainer_resume")

_LAYER = BoundedFolder(_PREFIX, _INTERFACES)


def test_the_folder_holds_only_the_declared_packages():
    assert _LAYER.entries() == set(_INTERFACES)
    assert _LAYER.reexports_nothing(), (
        "sealed/infrastructure/__init__.py re-exports nothing: a torch-free "
        "importer of one package must not load the others"
    )


@pytest.mark.parametrize("package", sorted(_INTERFACES))
def test_each_package_declares_the_interface_listed_here(package):
    assert _LAYER.declared_interface(package) == _INTERFACES[package]


def test_code_outside_a_package_uses_only_its_interface():
    violations = _LAYER.interface_violations()
    assert not violations, report("reaching past a package's interface:", violations)


#: This repository's packages above ``price_predictor``, and its scripts.
_OWN_CODE = ("sealed", "draft", "effects", "scripts")


def _direction_violation(package: str, module: str) -> bool:
    """Whether ``package`` importing ``module`` goes against the declared directions."""
    if module.split(".")[0] not in _OWN_CODE:
        return False
    if package == "command_line":
        return not module.startswith("sealed.")
    if module == "sealed.domain" or module.startswith("sealed.domain."):
        return False
    sibling = module.removeprefix(_PREFIX + ".").split(".")[0]
    return not (module.startswith(_PREFIX + ".") and sibling in {package, *_MAY_IMPORT[package]})


@pytest.mark.parametrize("package", sorted(_INTERFACES))
def test_a_package_imports_only_along_the_declared_directions(package):
    violations = import_violations(
        _LAYER.package_files(package), lambda module: _direction_violation(package, module),
    )
    assert not violations, report(f"{package} may not import:", violations)


@pytest.fixture(scope="module")
def torch_free_verdicts() -> dict[str, str]:
    return torch_verdicts([f"{_PREFIX}.{package}" for package in _TORCH_FREE])


@pytest.mark.parametrize("package", _TORCH_FREE)
def test_a_torch_free_package_loads_no_torch(package, torch_free_verdicts):
    assert not torch_free_verdicts[f"{_PREFIX}.{package}"]
