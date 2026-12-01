"""The knowledge probes' interaction pairs read their keys through the sidecar join."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from effect_knowledge_probes import common, ladder
from effect_knowledge_probes.line_labelling import InteractionPair
from effect_knowledge_probes.line_ladders import MIN_LADDER_ITEMS
from effect_knowledge_probes.pair_ladders import pair_ladder

from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS

AVEN_AUGUR = "cardsfolder/a/aven_augur.txt"
KEYWORD = {"script_file": AVEN_AUGUR, "face": 0, "trait_kind": "keyword",
           "index_within_kind": 0}


def test_a_pair_keyed_by_a_built_key_of_a_one_line_keyword_is_kept_with_its_lines_text(
    monkeypatch,
) -> None:
    """Since the key change a prowess or ward trigger keys as ``keyword n`` + ``built``,
    which no line declares: the join reads it as the keyword's line."""
    sidecars = common.sidecar_cache(GEN3_SIDECAR_FOLDERS)
    items = common.line_items(GEN3_SIDECAR_FOLDERS, "script")
    acting_text = common.acting_text_function(sidecars, "script")
    built = {**KEYWORD, "built": {"kind": "trigger", "index": 0}}
    seen: list = []

    def keep(data, rungs):
        seen.append(data)
        return ladder.LadderResult(n=len(data.y), rungs={})

    monkeypatch.setattr(ladder, "run_ladder", keep)
    for item in items:
        item.e = np.zeros(4, dtype=np.float32)
    pairs = [InteractionPair(built, KEYWORD, i % 2, "join") for i in range(MIN_LADDER_ITEMS)]
    out = pair_ladder(pairs, SimpleNamespace(e_dim=4), (items, acting_text))
    assert out["strata"]["all"]["n"] == MIN_LADDER_ITEMS
