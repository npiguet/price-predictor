"""The encoder probes' join table (``probe_join.build_join``)."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS

LABELS = ("play_score", "draw_score", "played_rate", "cast_lift",
         *(f"color_lift_{c}" for c in "WUBRG"))


@pytest.fixture
def encoder_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module


def _write_inputs(tmp_path, names):
    cards = tmp_path / "cards" / "g"
    cards.mkdir(parents=True)
    for name in names:
        stem = name.lower().replace(" ", "_")
        (cards / f"{stem}.txt").write_text(
            f"name: {name}\nmana cost: {{1}}{{G}}\ntypes: creature bear\n"
            "power toughness: 2/2\n", encoding="utf-8")
        np.savez(cards / f"{stem}.npz", embedding=np.zeros(544, dtype=np.float32))
    header = ["card_name", "wins_when_played", "wins_when_in_deck", "losses_when_played",
              "losses_when_in_deck"] + [f"{k}_{h}" for h in LABELS for k in ("raw", "shrunk")]
    rows = [";".join([name, "3", "5", "2", "4"] + ["0.1"] * 2 * len(LABELS)) for name in names]
    (tmp_path / "wr.txt").write_text("\n".join([";".join(header), *rows]) + "\n",
                                     encoding="utf-8")


def test_every_label_joined_still_writes_a_readable_unjoined_csv(encoder_probes, tmp_path):
    paths_mod = encoder_probes("probe_paths")
    join_mod = encoder_probes("probe_join")
    _write_inputs(tmp_path, ["Grizzly Bears", "Balduvian Bears"])
    paths = paths_mod.EncoderPaths(
        out_dir=tmp_path, cards_path=tmp_path / "cards", winnability_labels=tmp_path / "wr.txt",
        forge_hints=tmp_path / "none.csv", all_printings=tmp_path / "none.json")

    join = join_mod.build_join(paths)

    assert sorted(join["name"]) == ["Balduvian Bears", "Grizzly Bears"]
    unjoined = pd.read_csv(paths.unjoined)
    assert list(unjoined.columns) == ["name", "reason", "n_in_deck"]
    assert unjoined.empty
