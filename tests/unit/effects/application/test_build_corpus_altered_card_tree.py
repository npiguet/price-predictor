"""The altered-card tree: capped, weighted and recorded like any other source."""

from __future__ import annotations

from pathlib import Path

import pytest

from effects.domain.corpus_plan import BuildCorpusError
from effects.domain.provenance import ProvenanceKey, ProvenanceSidecar, SidecarLine
from effects.domain.script_text import script_reading
from effects.infrastructure.corpus_store import CorpusStore
from effects.infrastructure.sidecar_io import sidecar_path_for
from tests.unit.effects.application.build_corpus_support import (
    _resolution,
    _write_corpus,
)
from tests.unit.effects.file_builders import write_ended_shard, write_sidecar

_ALTERED_CARD_FILE = "altered-card-scripts/bolt_numdmg_2.txt"


_ALTERED_CARD_KEY = ProvenanceKey(_ALTERED_CARD_FILE, 0, "spell", 0)


_ALTERED_CARD_TEXT = "SP$ DealDamage | NumDmg$ 2"


def _write_altered_card(root: Path, script_file: str, text: str) -> None:
    """A sidecar in the flat altered-card tree, which carries no prose surface.

    `collect-altered-cards` writes the perturbed *source* script and a sidecar
    beside it; nothing converts it, so `script_text` is the only surface the
    line has.
    """
    relative = script_file.split("/", 1)[1]
    path = root / "altered-card-scripts" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    write_sidecar(
        ProvenanceSidecar(
            card="Bolt Altered",
            script_file=script_file,
            lines=(
                SidecarLine(
                    line_index=0, line_kind="spell",
                    provenance=(_ALTERED_CARD_KEY,), script_text=text, prose_offset=0,
                ),
            ),
        ),
        sidecar_path_for(path),
    )


@pytest.fixture(scope="module")
def a_corpus_with_altered_cards(tmp_path_factory):
    """The ordinary fixture plus an altered-card tree and a shard that uses it."""
    root = tmp_path_factory.mktemp("altered-cards") / "source"
    fixture = _write_corpus(root)
    _write_altered_card(root, _ALTERED_CARD_FILE, _ALTERED_CARD_TEXT)
    write_ended_shard(
        fixture.records / "altered-cards" / "run.0-v.jsonl.gz",
        [
            _resolution(f"g-var.{i}", "g-var", ability=(_ALTERED_CARD_KEY,))
            for i in range(6)
        ],
    )
    return fixture, str(root / "altered-card-scripts")


@pytest.fixture(scope="module")
def altered_card_build(tmp_path_factory, a_corpus_with_altered_cards) -> CorpusStore:
    """``a_corpus_with_altered_cards`` built with its altered-card tree."""
    fixture, altered_card_root = a_corpus_with_altered_cards
    output = tmp_path_factory.mktemp("altered-card-build") / "curated"
    return fixture.build(output, altered_card_scripts=altered_card_root)


def test_an_altered_card_text_is_capped_and_weighted_like_any_other(altered_card_build):
    """FR-138/FR-141 do not exempt the altered-card tree.

    Without `--altered-card-scripts` an altered-card line resolves to no text at all, so
    it lands in neither the rarity table nor the per-text cap while every real
    ability is in both — uncapped records competing against capped ones.
    """
    assert script_reading(_ALTERED_CARD_TEXT) in altered_card_build.load().rarity


def test_without_the_altered_card_tree_the_build_is_refused(
    tmp_path: Path, a_corpus_with_altered_cards,
):
    """The state this flag exists to end is refused, naming the tree, before
    anything under ``--output`` is touched."""
    fixture, _ = a_corpus_with_altered_cards

    with pytest.raises(BuildCorpusError, match="altered-card-scripts"):
        fixture.build(tmp_path / "curated")

    assert not (tmp_path / "curated").exists()


def test_the_manifest_records_the_altered_card_tree_it_read(
    a_corpus_with_altered_cards, altered_card_build,
):
    """Which trees resolved decides which texts the rarity table names."""
    _, altered_card_root = a_corpus_with_altered_cards
    recorded = altered_card_build.load().altered_card_scripts
    assert recorded == Path(altered_card_root).resolve().as_posix()


# ── quality, the gate-one slice, per-source reporting, repacking ───────
