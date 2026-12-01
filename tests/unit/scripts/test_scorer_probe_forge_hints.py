"""forge_hints' card-script reader: faces, first ManaCost/Types lines and the
AI:RemoveDeck kinds, with the scan's tallies."""

from __future__ import annotations

from collections import Counter

from scorer_probes import forge_hints as fh

SPLIT = """Name:Fire
ManaCost:1 R
Types:Instant
AI:RemoveDeck:Random
AI:RemoveDeck:All
AI:DeckHints:Type$Wizard
ALTERNATE
Name:Ice
ManaCost:1 U
Types:Instant
"""


def test_a_script_gives_its_faces_first_cost_and_first_kind(tmp_path):
    path = tmp_path / "fire_ice.txt"
    path.write_text(SPLIT, encoding="utf-8")
    stats = Counter()
    rec = fh.parse_script(path, stats)
    assert rec == {"primary": "Fire", "faces": ["Fire", "Ice"], "kind": "Random",
                   "mv": 2.0, "is_creature": 0}
    assert stats["scripts_with_removedeck"] == 1 and stats["removedeck_Random"] == 1
    assert stats["ai_line:DeckHints:Type$Wizard"] == 1 and stats["files_parsed"] == 1


def test_a_script_without_a_name_is_counted_and_skipped(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "nameless.txt").write_text("Types:Creature Elf\n", encoding="utf-8")
    (tmp_path / "a" / "elf.txt").write_text("Name:Elf\nManaCost:G\nTypes:Creature Elf\n",
                                            encoding="utf-8")
    records, stats = fh.scan_card_scripts(tmp_path)
    assert [r["primary"] for r in records] == ["Elf"] and records[0]["is_creature"] == 1
    assert (stats["files_found"], stats["files_parsed"], stats["no_name_line"]) == (2, 2, 1)


def test_the_summary_reports_shares_of_the_rows(capsys, tmp_path):
    rows = [{"ai_remove_deck": 1, "ai_remove_deck_kind": "All", "draft_rank": "0.5",
             "is_creature": 1, "mv": "3"},
            {"ai_remove_deck": 0, "ai_remove_deck_kind": "", "draft_rank": "",
             "is_creature": 0, "mv": ""}]
    fh.print_summary(tmp_path / "x.csv", rows, Counter(joined_face_rows=1))
    out = capsys.readouterr().out
    assert "ai_remove_deck=1        : 1 (50.0%)" in out
    assert "ranked AND blacklisted  : 1" in out
