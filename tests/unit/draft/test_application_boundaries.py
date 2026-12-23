"""The entries of ``draft.application`` and what each shows the rest of the code.

``draft.application.train_draft_agent`` is a folder of three commands' packages rather
than an entry: each trainer is one, and what the three share is private to the folder.
Kept that way by parsing the source tree (``boundary_checks``), as for
``sealed.application`` (``tests/unit/sealed/test_application_boundaries.py``).
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_PREFIX = "draft.application"
_TRAINERS = f"{_PREFIX}.train_draft_agent"

#: Each entry's interface. Widening one is a decision: it is made here.
_ENTRIES: dict[str, set[str]] = {
    "analyze_generated_decks": {"agent_decks"},
    "generate_draft_data": {
        "GenerateDraftDataConfig", "LiveDrafts", "MaxConsecutiveFaultsError", "deck_labeler",
        "generate_draft_data",
    },
    "piloted_drafters": {
        "AgentPickService", "AgentRegistry", "AgentRegistryError", "PickFault", "Picking",
    },
    "play_draft_games": {"PlayDraftGamesConfig", "play_draft_games"},
    "progress_log": {"format_duration", "log"},
    "validate_builder": {"ValidateBuilderConfig", "validate_builder"},
}
_TRAINER_ENTRIES: dict[str, set[str]] = {
    "imitation": {"TrainDraftAgentConfig", "train_draft_agent"},
    "online": {
        "OnlineConfigError", "TrainDraftAgentOnlineConfig", "parse_round_log",
        "train_draft_agent_online", "validate_config",
    },
    "rl": {"TrainDraftAgentRLConfig", "train_draft_agent_rl"},
}

_LAYER = BoundedFolder(_PREFIX, _ENTRIES, subfolders=frozenset({"train_draft_agent"}))
_TRAINER_FOLDER = BoundedFolder(
    _TRAINERS, _TRAINER_ENTRIES, shared=frozenset({"_examples", "_schedule"}))
_FOLDERS = {"the layer": _LAYER, "the trainers": _TRAINER_FOLDER}


@pytest.mark.parametrize("folder", _FOLDERS.values(), ids=_FOLDERS)
def test_the_folder_holds_only_the_declared_entries(folder):
    assert folder.entries() == set(folder.interfaces) | folder.subfolders | folder.shared
    assert folder.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize(
    ("folder", "entry"),
    [(folder, entry) for folder in _FOLDERS.values() for entry in sorted(folder.interfaces)])
def test_each_entry_declares_the_interface_listed_here(folder, entry):
    assert folder.declared_interface(entry) == folder.interfaces[entry]


@pytest.mark.parametrize("folder", _FOLDERS.values(), ids=_FOLDERS)
def test_code_outside_an_entry_uses_only_its_interface(folder):
    violations = folder.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


@pytest.mark.parametrize("trainer", sorted(_TRAINER_ENTRIES))
def test_importing_anything_else_of_the_application_does_not_load_a_trainer(trainer):
    others = set(_LAYER.all_files()) - set(_TRAINER_FOLDER.package_files(trainer))
    violations = import_violations(
        sorted(others), lambda module: module.startswith(f"{_TRAINERS}.{trainer}"))
    assert not violations, report(f"only the command line may import {trainer}:", violations)


def _above_or_beside(module: str) -> bool:
    """Whether ``module`` is what the application may not import: the command line that
    composes it, or the code built on ``draft``."""
    return (
        module.startswith("draft.infrastructure.command_line")
        or module.split(".")[0] in ("effects", "scripts")
    )


def test_the_application_imports_the_adapters_and_never_the_command_line():
    violations = import_violations(_LAYER.all_files(), _above_or_beside)
    assert not violations, report("draft.application may not import:", violations)


def test_the_progress_log_loads_no_torch():
    module = f"{_PREFIX}.progress_log"
    assert not torch_verdicts([module])[module]
