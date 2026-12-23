"""The entries of ``draft.domain`` and what each shows the rest of the code.

An entry is one concept of a draft: a package with private modules or a single
module, whose ``__all__`` lists the names the rest of the code uses. This file
keeps it that way by parsing the source tree (``boundary_checks``), and keeps the
layer at the bottom: it imports no other layer of ``draft``. An entry's own test
folder, ``tests/unit/draft/domain/<entry>/``, is the one place that may reach its
private modules.
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report
from tests.unit.conftest import OWN_PACKAGES
from tests.unit.torch_free import torch_verdicts

_PREFIX = "draft.domain"

#: Each entry's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "agent_mix": {"FORGE_BUILTINS", "AgentMixError", "format_agent_mix", "parse_agent_mix"},
    "agent_model": {
        "CriticScale", "DraftAgentArchitectureError", "DraftAgentConfig", "DraftAgentModel",
        "PickBatch",
    },
    "draft_record": {
        "Booster", "DraftGeometry", "DraftRecord", "Drafter", "leave_one_out_rewards",
    },
    "pick_state": {
        "NUM_TYPES", "TYPE_PACK", "TYPE_PASSED", "TYPE_POOL", "TYPE_TAKEN", "DraftState",
        "OnlineDraftStateTracker", "PickPosition", "RawPickState", "build_state",
        "iter_seat_pick_states",
    },
}

#: The entries that load no torch: the flag checks, the corpus readers and the
#: worker launches import them alone.
_TORCH_FREE: tuple[str, ...] = ("agent_mix", "draft_record", "pick_state")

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


def _outside_the_domain(module: str) -> bool:
    """Whether ``module`` is ours, but of no domain below or beside this one."""
    if module.split(".")[0] not in (*OWN_PACKAGES, "scripts"):
        return False
    return not module.startswith(("draft.domain", "sealed.domain", "cards.domain"))


def test_the_domain_imports_no_other_layer():
    violations = import_violations(_LAYER.all_files(), _outside_the_domain)
    assert not violations, report("draft.domain may not import:", violations)


@pytest.fixture(scope="module")
def torch_free_verdicts() -> dict[str, str]:
    return torch_verdicts([f"{_PREFIX}.{entry}" for entry in _TORCH_FREE])


@pytest.mark.parametrize("entry", _TORCH_FREE)
def test_a_torch_free_entry_loads_no_torch(entry, torch_free_verdicts):
    assert not torch_free_verdicts[f"{_PREFIX}.{entry}"]
