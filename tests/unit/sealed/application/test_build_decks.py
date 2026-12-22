"""Unit tests for BuildDecksUseCase."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sealed.application.build_decks import BuildDecksConfig, BuildDecksUseCase
from sealed.domain.card_embedding_layout import FEATURE_COUNT, IS_LAND
from sealed.domain.deck_search import DeckSearch, DeckSearchSettings
from sealed.infrastructure.command_line import build_parser
from tests.unit.sealed.checkpoint_files import TINY_SCORER, tiny_scorer

D_MODEL = TINY_SCORER.d_model
_IS_LAND_OFFSET = D_MODEL - FEATURE_COUNT + IS_LAND


def _write_pools(path: Path, pools: list[tuple[str, list[str]]]) -> None:
    path.write_text(
        "\n".join(f"{set_code};" + "|".join(names) for set_code, names in pools)
        + "\n",
        encoding="utf-8",
    )


def _make_locator(known_cards: set[str]) -> MagicMock:
    """Locator that returns deterministic embeddings for known cards, None otherwise.

    `text` returns a stub with `mana_cost_line()` returning `None`,
    which `compute_basic_lands` accepts (it falls back to even WUBRG split).
    """
    locator = MagicMock()
    rng = np.random.default_rng(7)
    embeddings: dict[str, np.ndarray] = {}
    for n in known_cards:
        emb = rng.standard_normal(D_MODEL).astype(np.float32)
        emb[_IS_LAND_OFFSET] = 0.0  # synthetic nonland card — no land flag set
        embeddings[n] = emb

    def load_embedding(name: str):
        return embeddings.get(name)

    def load_text(name: str):
        if name not in known_cards:
            return None
        text = MagicMock()
        text.mana_cost_line.return_value = None
        return text

    locator.embedding.side_effect = load_embedding
    locator.text.side_effect = load_text
    return locator


def _patch_use_case(model, locator):
    """Patch the loader and locator constructor used by BuildDecksUseCase."""
    use_case = BuildDecksUseCase()
    use_case._load_model = MagicMock(return_value=model)
    return use_case, patch(
        "sealed.application.build_decks.ConvertedCards",
        return_value=locator,
    )


def _build_decks(
    tmp_path: Path, pools: list[tuple[str, list[str]]], known: set[str] | None = None,
    **config_fields,
) -> tuple[int, BuildDecksConfig]:
    """Run build-decks over ``pools`` with a fresh model and a locator knowing
    ``known`` (default: every pool card); return the decks written and the config.

    The config labels decks ``gen-test`` and writes ``decks.txt`` under
    ``tmp_path``, and searches greedily for two steps (the search has its own
    tests), unless ``config_fields`` says otherwise.
    """
    pools_path = tmp_path / "pools.txt"
    _write_pools(pools_path, pools)
    if known is None:
        known = {name for _, names in pools for name in names}
    use_case, locator_patch = _patch_use_case(tiny_scorer().eval(), _make_locator(known))
    config = BuildDecksConfig(**{
        "pools_path": pools_path,
        "label": "gen-test",
        "checkpoint": tmp_path / "fake.pt",
        "cards_path": tmp_path / "cards",
        "output": tmp_path / "decks.txt",
        "sa_temperature": 0.0,
        "sa_max_iterations": 2,
        **config_fields,
    })
    with locator_patch:
        written = use_case.execute(config)
    return written, config


_POOL = [f"card_{i}" for i in range(30)]


class TestBuildDecksUseCase:
    def test_writes_one_line_per_pool_with_set_code_prefix(self, tmp_path):
        written, config = _build_decks(tmp_path, [("MH3", _POOL), ("BLB", _POOL)])

        assert written == 2
        lines = config.output.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("gen-test;MH3;")
        assert lines[1].startswith("gen-test;BLB;")

    def test_each_deck_has_40_cards(self, tmp_path):
        _, config = _build_decks(tmp_path, [("MH3", _POOL)])

        line = config.output.read_text(encoding="utf-8").strip()
        label, set_code, names_field = line.split(";", 2)
        assert label == "gen-test"
        assert set_code == "MH3"
        assert len(names_field.split("|")) == 40

    def test_pool_with_too_few_embeddable_cards_is_skipped(self, tmp_path):
        small_pool = [f"card_{i}" for i in range(10)]  # < 23
        big_pool = [f"big_{i}" for i in range(30)]

        written, config = _build_decks(tmp_path, [("MH3", small_pool), ("BLB", big_pool)])

        assert written == 1
        lines = config.output.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("gen-test;BLB;")

    def test_pool_with_only_unknown_cards_is_skipped(self, tmp_path):
        """Cards not present in the locator are filtered out."""
        pool_names = [f"missing_{i}" for i in range(30)]

        written, config = _build_decks(tmp_path, [("MH3", pool_names)], known=set())

        assert written == 0
        assert config.output.read_text(encoding="utf-8") == ""

    def test_label_appears_as_first_column_for_every_deck(self, tmp_path):
        _, config = _build_decks(
            tmp_path, [("MH3", _POOL), ("BLB", _POOL)], label="gen-3-experimental",
        )

        for line in config.output.read_text(encoding="utf-8").strip().splitlines():
            assert line.split(";", 1)[0] == "gen-3-experimental"

    def test_creates_output_parent_directory(self, tmp_path):
        _, config = _build_decks(
            tmp_path, [("MH3", _POOL)], output=tmp_path / "nested" / "out" / "decks.txt",
        )

        assert config.output.exists()


class TestSearchSettings:
    """What the search runs with, read off the search ``execute`` builds."""

    _FIELDS = {"sa_temperature": 0.5, "sa_cooling": 0.7, "sa_max_iterations": 3, "restarts": 2}

    def test_the_config_s_four_settings_reach_the_search(self, tmp_path):
        with patch("sealed.application.build_decks.DeckSearch", side_effect=DeckSearch) as search:
            _build_decks(tmp_path, [("MH3", _POOL)], **self._FIELDS)

        assert search.call_args.args[2] == DeckSearchSettings(
            temperature=0.5, cooling=0.7, max_iterations=3, restarts=2,
        )

    @pytest.mark.parametrize("field", _FIELDS)
    def test_the_config_and_the_command_share_a_default(self, tmp_path, field):
        flags = build_parser().parse_args([
            "build-decks", "--pools-path", "p.txt", "--label", "x", "--cards-path", "cards",
            "--checkpoint", "s.pt", "--output", "d.txt",
        ])
        config = BuildDecksConfig(tmp_path, "x", tmp_path, tmp_path, tmp_path)

        assert getattr(flags, field) == getattr(config, field)


_ALL_CARDS = [f"card_{i}" for i in range(90)]
#: Three pools with disjoint card lists.
_THREE_POOLS = [
    ("MH3", _ALL_CARDS[:30]),
    ("BLB", _ALL_CARDS[30:60]),
    ("RVR", _ALL_CARDS[60:90]),
]


class TestResume:
    """``--resume`` controls whether the output file is truncated (default)
    or appended to with the first ``N`` pools skipped (where ``N`` is the
    count of complete lines already in the output file)."""

    def test_resume_with_one_existing_line_skips_first_pool(self, tmp_path):
        output = tmp_path / "decks.txt"
        existing = "gen-test;MH3;preexisting_card_0|preexisting_card_1\n"
        output.write_text(existing, encoding="utf-8")

        written, _ = _build_decks(tmp_path, _THREE_POOLS, resume=True)

        assert written == 2  # only the last 2 pools are processed
        lines = output.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert lines[0] == existing.rstrip("\n")  # pre-existing line untouched
        assert lines[1].startswith("gen-test;BLB;")
        assert lines[2].startswith("gen-test;RVR;")

    def test_resume_with_empty_output_starts_from_beginning(self, tmp_path):
        output = tmp_path / "decks.txt"
        output.write_text("", encoding="utf-8")

        written, _ = _build_decks(tmp_path, _THREE_POOLS, resume=True)

        assert written == 3
        lines = output.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("gen-test;MH3;")

    def test_resume_with_missing_output_starts_from_beginning(self, tmp_path):
        output = tmp_path / "decks.txt"  # does not exist

        written, _ = _build_decks(tmp_path, _THREE_POOLS, resume=True)

        assert written == 3
        assert output.exists()

    def test_resume_truncates_partial_last_line(self, tmp_path):
        output = tmp_path / "decks.txt"
        # One complete line + a partial line with no trailing newline
        # (simulating a process killed between two of the per-deck
        # out.write() calls).
        output.write_text(
            "gen-test;MH3;complete_line\n"
            "gen-test;BLB;partial_line_no_newline",
            encoding="utf-8",
        )

        _build_decks(tmp_path, _THREE_POOLS, resume=True)

        text = output.read_text(encoding="utf-8")
        # Skip count was 1 (only one complete line). The partial line is
        # truncated, then the last 2 pools are appended.
        assert "partial_line_no_newline" not in text
        lines = text.splitlines()
        assert len(lines) == 3
        assert lines[0] == "gen-test;MH3;complete_line"
        assert lines[1].startswith("gen-test;BLB;")
        assert lines[2].startswith("gen-test;RVR;")

    def test_default_truncates_existing_file(self, tmp_path):
        """Without ``--resume``, the output file is overwritten — regression
        guard for the default behavior."""
        output = tmp_path / "decks.txt"
        output.write_text(
            "old-label;FOO;old_card_1|old_card_2\n", encoding="utf-8",
        )

        written, _ = _build_decks(tmp_path, _THREE_POOLS)  # resume defaults to False

        assert written == 3
        text = output.read_text(encoding="utf-8")
        assert "old-label" not in text
        assert "old_card_1" not in text
        assert text.count("\n") == 3
