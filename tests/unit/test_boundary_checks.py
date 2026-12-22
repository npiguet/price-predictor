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


def test_the_invitation_is_for_the_named_entry_only(repository):
    elsewhere = dataclasses.replace(
        _FOLDER, may_reach_inside={"stock": frozenset({_OUTSIDER})})

    assert len(elsewhere.interface_violations()) == 2
