"""The entries of ``draft.infrastructure`` and what each shows the rest of the code.

Kept that way by parsing the source tree (``boundary_checks``), as for
``sealed.infrastructure``: code outside an entry imports only the names listed here, from
the entry itself; the entries import each other only along the directions declared here;
and those that need no torch load none. An entry's own test folder,
``tests/unit/draft/infrastructure/<entry>/``, may reach its private modules.
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_PREFIX = "draft.infrastructure"

#: Each entry's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "agent_checkpoints": {"AgentCheckpoint", "RunCheckpoints", "load_agent", "load_checkpoint"},
    "command_line": {"build_parser", "main"},
    "draft_game_worker": {"DraftGameLaunch", "PodTable", "start_draft_game_worker"},
    "draft_worker": {
        "LIVE_PACKS", "Abandoned", "DraftTranscript", "DraftWorker", "DraftWorkerLaunch",
        "MalformedPickRequest", "PickRequest", "start_draft_worker",
    },
    "drafts_corpus": {
        "MissingDraftField", "append_record", "count_complete_records",
        "exit_2_on_missing_draft_field", "read_records",
    },
}

#: ``command_line`` is the composition root: the only entry that may import a sibling or
#: ``draft.application``. The others import ``draft.domain`` and the packages below.
_ROOT = "command_line"

#: The command line loads none, so that ``--help`` and a refused run pay for none.
_TORCH_FREE = ("command_line", "draft_game_worker", "draft_worker", "drafts_corpus")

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


def _goes_up_or_sideways(entry: str, module: str) -> bool:
    """Whether ``entry`` importing ``module`` goes against the declared directions."""
    if module.split(".")[0] in ("effects", "scripts"):
        return True
    if entry == _ROOT or not module.startswith("draft."):
        return False
    return not module.startswith(("draft.domain", f"{_PREFIX}.{entry}"))


@pytest.mark.parametrize("entry", sorted(_INTERFACES))
def test_an_entry_imports_only_along_the_declared_directions(entry):
    violations = import_violations(
        _LAYER.package_files(entry), lambda module: _goes_up_or_sideways(entry, module))
    assert not violations, report(f"{entry} may not import:", violations)


@pytest.fixture(scope="module")
def torch_free_verdicts() -> dict[str, str]:
    return torch_verdicts([f"{_PREFIX}.{entry}" for entry in _TORCH_FREE])


@pytest.mark.parametrize("entry", _TORCH_FREE)
def test_a_torch_free_entry_loads_no_torch(entry, torch_free_verdicts):
    assert not torch_free_verdicts[f"{_PREFIX}.{entry}"]
