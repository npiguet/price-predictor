"""Which package of ``src/`` may import which.

The packages are ordered: each imports packages below it only. Imports inside
function bodies count, as they are dependencies too. The packages import neither
``scripts/`` nor ``tests/``, which are not installed.
"""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import ROOT, import_violations, python_files, report
from tests.unit.conftest import OWN_PACKAGES

_SRC = ROOT / "src"

#: Each package's allowed imports, lowest package first.
_MAY_IMPORT: dict[str, set[str]] = {
    "run_files": set(),
    "cards": set(),
    "forge_runner": {"run_files"},
    "price_predictor": {"run_files", "cards", "forge_runner"},
    "sealed": {"run_files", "cards", "forge_runner", "price_predictor"},
    "draft": {"run_files", "cards", "forge_runner", "price_predictor", "sealed"},
    "effects": {"run_files", "cards", "forge_runner", "price_predictor", "sealed"},
}

_NOT_INSTALLED = {"scripts", "tests"}


def _packages_on_disk() -> set[str]:
    return {folder.name for folder in _SRC.iterdir() if (folder / "__init__.py").is_file()}


def test_every_package_is_listed_here():
    assert set(_MAY_IMPORT) == _packages_on_disk()


def test_the_kill_guard_watches_every_package():
    """``KillGuard`` replaces the process-tree kill in the modules of these packages only."""
    assert set(OWN_PACKAGES) == _packages_on_disk()


@pytest.mark.parametrize("package", _MAY_IMPORT)
def test_a_package_imports_only_the_packages_below_it(package):
    refused = (set(_MAY_IMPORT) | _NOT_INSTALLED) - _MAY_IMPORT[package] - {package}

    violations = import_violations(
        python_files(_SRC / package), lambda module: module.split(".")[0] in refused,
    )

    assert not violations, report(f"{package} may not import:", violations)
