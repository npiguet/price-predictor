"""The boundary checks themselves, over a made-up source tree."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.unit import boundary_checks
from tests.unit.boundary_checks import BoundedFolder

_OUTSIDER = "tests/unit/reaches_in.py"

_FOLDER = BoundedFolder("shop.domain", {"till": {"Till"}, "stock": {"Stock"}})


@pytest.fixture
def repository(tmp_path, monkeypatch) -> Path:
    """``shop.domain`` with its two entries, and one test file outside them."""
    monkeypatch.setattr(boundary_checks, "ROOT", tmp_path)
    for path, source in {
        "src/shop/domain/till/__init__.py": '__all__ = ["Till"]\n',
        "src/shop/domain/till/_drawer.py": "class Till: ...\n",
        "src/shop/domain/stock.py": '__all__ = ["Stock"]\n',
        "scripts/count.py": "from shop.domain.till import Till\n",
        _OUTSIDER: "from shop.domain.till._drawer import Till\nNAME = 'shop.domain.till._drawer'\n",
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(source, encoding="utf-8")
    return tmp_path


def test_a_file_outside_an_entry_may_not_use_its_private_modules(repository):
    violations = _FOLDER.interface_violations()

    assert len(violations) == 2, violations
    assert all(violation.startswith(_OUTSIDER) for violation in violations)


def test_an_invited_file_may(repository):
    invited = dataclasses.replace(
        _FOLDER, may_reach_inside={"till": frozenset({_OUTSIDER})})

    assert invited.interface_violations() == []


def test_a_subfolder_is_left_to_the_checks_of_its_own(repository):
    outer = dataclasses.replace(
        _FOLDER, interfaces={"stock": {"Stock"}}, subfolders=frozenset({"till"}))

    assert outer.interface_violations() == []


def test_a_shared_module_is_for_the_folder_and_its_tests_alone(repository):
    using = "from shop.domain._prices import PRICE\n"
    (repository / "src/shop/domain/_prices.py").write_text("PRICE = 1\n")
    (repository / "src/shop/domain/stock.py").write_text(using + '__all__ = ["Stock"]\n')
    (repository / "tests/unit/shop/domain").mkdir(parents=True)
    (repository / "tests/unit/shop/domain/test_prices.py").write_text(using)
    (repository / "scripts/reads_prices.py").write_text(using)
    boundary_checks.python_files.cache_clear()
    shared = dataclasses.replace(
        _FOLDER, may_reach_inside={"till": frozenset({_OUTSIDER})},
        shared=frozenset({"_prices"}))

    [violation] = shared.interface_violations()
    assert violation.startswith("scripts/reads_prices.py")


def test_the_invitation_is_for_the_named_entry_only(repository):
    elsewhere = dataclasses.replace(
        _FOLDER, may_reach_inside={"stock": frozenset({_OUTSIDER})})

    assert len(elsewhere.interface_violations()) == 2
