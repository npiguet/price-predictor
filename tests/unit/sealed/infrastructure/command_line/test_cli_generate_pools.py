"""``generate-pools``: the set and the output directory it hands the connector."""

from __future__ import annotations

from pathlib import Path

from sealed.infrastructure.command_line import build_parser


def _run(monkeypatch, *argv):
    """Run ``generate-pools`` with a fake connector: its exit code and the set
    and the directory the connector was given."""
    seen = []

    class FakeConnector:
        def __init__(self, exclude_cards=None):
            pass

        def generate_pools(self, set_code, pool_count, pools_path):
            seen.append((set_code, pool_count, pools_path))

    monkeypatch.setattr("sealed.infrastructure.forge_workers.PlaytestConnector", FakeConnector)
    args = build_parser().parse_args(["generate-pools", *argv])
    return args.func(args), seen


def test_pools_path_is_used_as_given_when_no_set(monkeypatch):
    assert _run(monkeypatch, "--size", "1", "--pools-path", "pools/x") == (
        0, [(None, 1, Path("pools/x"))],
    )


def test_pools_path_fills_in_the_set(monkeypatch):
    assert _run(monkeypatch, "--set", "MH3", "--size", "1", "--pools-path", "pools/{set}") == (
        0, [("MH3", 1, Path("pools/MH3"))],
    )
