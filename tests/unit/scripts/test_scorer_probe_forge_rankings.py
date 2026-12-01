"""Forge's draft-ranking readers, as ``ReadDraftRankings`` reads the files."""

from __future__ import annotations

from scorer_probes import forge_rankings as fr

RNK = "\n".join(["//Rank|Name|Rarity|Set", "#1|Lavalanche|R|ARB", "#2|Fire // Ice|U|ARB",
                 "bad line", "#x|Odd|C|ARB", "#4|Lim-Dûl's Vault|U|ARB", "",
                 "#5|After The Blank|C|ARB"]) + "\n"


def test_entries_stop_at_the_first_blank_line_and_count_bad_lines(tmp_path):
    (tmp_path / "arb.rnk").write_text(RNK, encoding="utf-8")
    entries, stats = fr.read_ranking_entries(tmp_path)
    assert [(e.rank, e.name) for e in entries] == [(1, "Lavalanche"), (2, "Fire // Ice"),
                                                    (4, "Lim-Dûl's Vault")]
    assert (stats["rnk_files"], stats["malformed"], stats["bad_rank"]) == (1, 1, 1)
    assert fr.edition_sizes(entries) == {"ARB": 4}


def test_rankings_are_normalized_by_set_size_under_forges_lookup_key(tmp_path):
    (tmp_path / "arb.rnk").write_text(RNK, encoding="utf-8")
    ranks, stats = fr.read_rankings(tmp_path)
    assert ranks == {"Lavalanche": [0.25], "Fire Ice": [0.5], "Lim-Dul's Vault": [1.0]}
    assert stats["ranking_distinct_names"] == 3
