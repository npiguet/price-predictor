"""What the packages see of ``run_files``: seven entries, each with its interface."""

from __future__ import annotations

from pathlib import Path

import pytest

from run_files.run_manifest import _manifest
from tests.unit.boundary_checks import ROOT, BoundedFolder, report
from tests.unit.torch_free import torch_verdicts

_INTERFACES: dict[str, set[str]] = {
    "append_only": {
        "count_complete_lines", "count_complete_lines_and_truncate_partial",
        "has_shard_record", "iter_complete_lines", "iter_gzip_complete_lines",
    },
    "atomic_write": {"write_atomically"},
    "dataclass_defaults": {"field_default"},
    "flag_types": {"add_dataclass_arg", "non_negative_int", "positive_int"},
    "run_manifest": {
        "MANIFEST_NAME", "READ_ONLY", "REFUSAL_DEST", "ManifestTable", "ScriptRun", "Writes",
        "annotate_run", "dispatch", "git_output", "labelled_paths", "refused_run_ids",
        "run_script", "subcommand_names", "tag_subcommands",
    },
    "torch_checkpoint": {
        "MissingCheckpointEntry", "copy_atomically", "exit_2_on_missing_entry",
        "load_checkpoint", "required_entry", "save_checkpoint",
    },
    "torch_training": {
        "clip_per_group", "kl_divergence", "masked_log_softmax", "policy_entropy",
        "select_device",
    },
}

#: The entries a file may import whole and call as ``append_only.iter_complete_lines``.
_WHOLE_MODULES = frozenset({"append_only", "torch_checkpoint", "torch_training"})

_FOLDER = BoundedFolder(
    "run_files", _INTERFACES, _WHOLE_MODULES,
    may_reach_inside={"run_manifest": frozenset({
        "tests/unit/run_manifests.py", "tests/unit/run_files/test_boundaries.py",
    })},
)

_TORCH_FREE = [entry for entry in _INTERFACES if not entry.startswith("torch_")]


def test_the_folder_holds_only_the_declared_entries():
    assert _FOLDER.entries() == set(_INTERFACES)
    assert _FOLDER.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize("entry", sorted(_INTERFACES))
def test_each_entry_declares_the_interface_listed_here(entry):
    assert _FOLDER.declared_interface(entry) == _INTERFACES[entry]


def test_code_outside_an_entry_uses_only_its_interface():
    violations = _FOLDER.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


def test_what_does_not_say_torch_loads_none():
    modules = [f"run_files.{entry}" for entry in _TORCH_FREE]
    assert torch_verdicts(modules) == dict.fromkeys(modules, "")


def test_the_manifest_reads_the_commit_of_the_checkout_it_runs_from():
    root = _manifest.repository_root()
    assert root == Path(ROOT)
    assert (root / "pyproject.toml").is_file()
