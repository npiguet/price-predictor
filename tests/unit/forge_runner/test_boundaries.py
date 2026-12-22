"""What the packages see of ``forge_runner``: its entries, each with its
interface, and which entry imports which."""

from __future__ import annotations

import pytest

from forge_runner import jvm
from tests.unit.boundary_checks import ROOT, BoundedFolder, import_violations, report
from tests.unit.torch_free import torch_verdicts

_INTERFACES: dict[str, set[str]] = {
    "conversion_record": {
        "CARD_TREE", "CONVERSION_MEMBER", "SIDECAR_SUFFIX", "TOKEN_TREE", "Conversion",
        "ConversionRefused", "collection_conversion", "collection_version",
        "connector_digest", "is_full_commit", "record_collection", "record_conversion",
        "recorded_collection_version", "require_joinable", "script_digest",
        "scripts_checkout", "sidecar_digest", "sidecar_paths", "trees_conversion",
    },
    "jvm": {
        "STAGED_MANIFEST", "ForgeWorkerTimeout", "JvmOptions", "OneShotRun",
        "bind_to_this_process", "build_forge_classpath", "build_jvm_command",
        "check_worker_prerequisites", "claim_staging", "custom_cards_dir", "forge_dir",
        "forge_module_jar", "kill_process_tree", "project_root", "resolve_connector_jar",
        "run_forge_worker", "unstage_custom_cards",
    },
    "worker_pool": {
        "ALLOW_DEGRADED_HELP", "DEFAULT_RECYCLE_SECONDS", "DEFAULT_STOP_TIMEOUT",
        "MAX_WORKERS", "RECYCLE_SECONDS_HELP", "RECYCLE_SECONDS_PROPERTY",
        "STOP_FILE_PROPERTY", "STOP_TIMEOUT_HELP", "ForgeWorkerPool", "PoolOptions",
        "WorkerEngineRefused", "WorkerFailure", "WorkerFailures", "WorkerLogFiles",
        "WorkerLogReport", "WorkerStartError", "WorkerStopSettings", "WorkerStops",
        "add_worker_stop_flags", "graceful_popen_options", "recycle_seconds",
        "render_fork_refusals", "render_hook_failures", "stop_timeout", "worker_count",
    },
}

#: The sibling entries each entry may import.
_MAY_IMPORT: dict[str, set[str]] = {
    "conversion_record": {"jvm"},
    "jvm": set(),
    "worker_pool": {"conversion_record", "jvm"},
}

#: ``jvm`` is called as ``jvm.run_forge_worker(...)`` where a test replaces it.
_WHOLE_MODULES = frozenset({"jvm"})

#: The process-tree kill's guards replace it below every name that holds it.
_KILL_GUARDS = {
    "tests/tree_kill_guard.py", "tests/unit/conftest.py",
    "tests/unit/test_no_real_process_kill.py", "tests/unit/test_process_kill_sources.py",
}

_FOLDER = BoundedFolder(
    "forge_runner", _INTERFACES, _WHOLE_MODULES,
    may_reach_inside={
        "conversion_record": frozenset({"tests/unit/conversion_fixtures.py"}),
        "jvm": frozenset({*_KILL_GUARDS, "tests/unit/forge_on_disk.py"}),
        "worker_pool": frozenset({"tests/tree_kill_guard.py", "tests/unit/worker_log_lines.py"}),
    },
)


def test_the_folder_holds_only_the_declared_entries():
    assert _FOLDER.entries() == set(_INTERFACES)
    assert _FOLDER.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize("entry", sorted(_INTERFACES))
def test_each_entry_declares_the_interface_listed_here(entry):
    assert _FOLDER.declared_interface(entry) == _INTERFACES[entry]


def test_code_outside_an_entry_uses_only_its_interface():
    violations = _FOLDER.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


@pytest.mark.parametrize("entry", sorted(_MAY_IMPORT))
def test_an_entry_imports_only_the_siblings_declared_for_it(entry):
    refused = set(_INTERFACES) - _MAY_IMPORT[entry] - {entry}
    violations = import_violations(
        _FOLDER.package_files(entry),
        lambda module: module.startswith("forge_runner.") and module.split(".")[1] in refused,
    )
    assert not violations, report(f"{entry} may not import:", violations)


def test_running_forge_loads_no_torch():
    modules = [f"forge_runner.{entry}" for entry in _INTERFACES]
    assert torch_verdicts(modules) == dict.fromkeys(modules, "")


def test_forge_is_looked_for_beside_this_checkout():
    assert jvm.project_root() == ROOT
    assert jvm.forge_dir() == ROOT.parent / "forge"
