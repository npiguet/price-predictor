"""``corpus_files.iter_match_outcomes``: the match-outcomes file read into
``MatchOutcome`` records."""

from __future__ import annotations

import gzip

import pytest

from sealed.domain.deck import BASIC_LAND_NAMES
from sealed.infrastructure.corpus_files import iter_match_outcomes

SAMPLE_LINE = (
    "2026-04-22T14:30:05Z;run-xyz;RVR;forge-best;gen-2;"
    "CardA|CardB;CardC|CardD;"
    "ABA;BAB;47"
)


def _parse(tmp_path, line):
    """The one match of a file holding ``line``."""
    path = tmp_path / "match-outcomes.txt"
    path.write_text(line + "\n", encoding="utf-8")
    (outcome,) = iter_match_outcomes(path)
    return outcome


class TestParseMatchOutcome:
    def test_basic_parse(self, tmp_path):
        outcome = _parse(tmp_path, SAMPLE_LINE)
        assert outcome.deck_a.cards == ("CardA", "CardB")
        assert outcome.deck_b.cards == ("CardC", "CardD")
        assert outcome.wins_a == 2
        assert outcome.wins_b == 1

    def test_metadata_fields_populated(self, tmp_path):
        outcome = _parse(tmp_path, SAMPLE_LINE)
        assert outcome.timestamp == "2026-04-22T14:30:05Z"
        assert outcome.run_id == "run-xyz"
        assert outcome.set_code == "RVR"
        assert outcome.method_a == "forge-best"
        assert outcome.method_b == "gen-2"
        assert outcome.games == "ABA"
        assert outcome.play == "BAB"
        assert outcome.duration_s == 47

    def test_winner_is_deck_with_two_wins(self, tmp_path):
        outcome = _parse(tmp_path, SAMPLE_LINE)
        assert outcome.winner_names == ["CardA", "CardB"]
        assert outcome.loser_names == ["CardC", "CardD"]

    def test_loser_wins_two(self, tmp_path):
        line = (
            "2026-04-22T14:30:05Z;run-xyz;RVR;forge-best;gen-2;"
            "A|B;C|D;BB;AA;12"
        )
        outcome = _parse(tmp_path, line)
        assert outcome.winner_names == ["C", "D"]
        assert outcome.loser_names == ["A", "B"]

    def test_two_game_sweep_parses(self, tmp_path):
        line = (
            "2026-04-22T14:30:05Z;run-xyz;RVR;forge-best;forge-3sub;"
            "X|Y;Z|W;AA;BA;12"
        )
        outcome = _parse(tmp_path, line)
        assert outcome.wins_a == 2
        assert outcome.wins_b == 0

    def test_wrong_field_count_rejected(self, tmp_path):
        legacy_line = "A|B;C|D;2;1"
        with pytest.raises(ValueError, match="10 semicolon"):
            _parse(tmp_path, legacy_line)


class TestBasicLandFiltering:
    def test_basic_lands_filtered(self, tmp_path):
        """Basic lands should be filtered from deck card lists during training-example build."""
        line = (
            "2026-04-22T14:30:05Z;run-xyz;RVR;forge-best;forge-3sub;"
            "Lightning Bolt|Mountain|Mountain|Forest;Llanowar Elves|Island|Plains;"
            "AA;BA;30"
        )
        outcome = _parse(tmp_path, line)
        winner_non_basic = [
            n for n in outcome.winner_names if n.lower() not in BASIC_LAND_NAMES
        ]
        assert "Lightning Bolt" in winner_non_basic
        assert "Mountain" not in winner_non_basic


class TestLoadMatchOutcomes:
    def test_load_from_file(self, tmp_path):
        f = tmp_path / "outcomes.txt"
        f.write_text(SAMPLE_LINE + "\n" + SAMPLE_LINE + "\n", encoding="utf-8")
        outcomes = list(iter_match_outcomes(f))
        assert len(outcomes) == 2
        assert outcomes[0].wins_a == 2

    def test_empty_lines_skipped(self, tmp_path):
        f = tmp_path / "outcomes.txt"
        f.write_text(SAMPLE_LINE + "\n\n\n" + SAMPLE_LINE + "\n", encoding="utf-8")
        outcomes = list(iter_match_outcomes(f))
        assert len(outcomes) == 2


class TestMalformedLinesAndGzip:
    def test_a_gzipped_file_reads_like_a_plain_one(self, tmp_path):
        path = tmp_path / "match-outcomes.txt.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(SAMPLE_LINE + "\n")
        assert [m.run_id for m in iter_match_outcomes(path)] == ["run-xyz"]

    def test_a_malformed_line_goes_to_on_malformed_and_is_skipped(self, tmp_path):
        path = tmp_path / "match-outcomes.txt"
        path.write_text(f"{SAMPLE_LINE}\nnot;a;match\n{SAMPLE_LINE}\n", encoding="utf-8")
        malformed: list[str] = []
        outcomes = list(iter_match_outcomes(path, on_malformed=malformed.append))
        assert len(outcomes) == 2
        assert malformed == ["not;a;match"]

    def test_without_on_malformed_a_malformed_line_raises(self, tmp_path):
        path = tmp_path / "match-outcomes.txt"
        path.write_text("not;a;match\n", encoding="utf-8")
        with pytest.raises(ValueError, match="10 semicolon"):
            list(iter_match_outcomes(path))
