"""The torch probe itself: a module that loads torch, or does not import, is
named, and those listed after it still get a verdict of their own."""

from __future__ import annotations

from tests.unit.torch_free import torch_verdicts


def test_each_module_gets_its_own_verdict():
    verdicts = torch_verdicts([
        "sealed.domain.deck", "sealed.domain.deck_scorer", "sealed.domain.no_such_module",
        "sealed.infrastructure.card_files",
    ])

    assert verdicts["sealed.domain.deck"] == ""
    assert verdicts["sealed.domain.deck_scorer"] == "loads torch"
    assert "ModuleNotFoundError" in verdicts["sealed.domain.no_such_module"]
    assert verdicts["sealed.infrastructure.card_files"] == ""


def test_the_conftests_every_unit_test_loads_load_no_torch():
    """They would cost each torch-free test file 600 MB and seconds."""
    modules = ["tests.unit.conftest", "tests.unit.sealed.conftest"]
    assert torch_verdicts(modules) == dict.fromkeys(modules, "")
