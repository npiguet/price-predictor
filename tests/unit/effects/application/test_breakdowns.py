"""The evaluation report's breakdowns (spec Story 6 scenarios 1–5).

The rows are real records from the fixture, grouped by the families
``effect_family`` gives them over their real sidecars; only the losses are made
up, because what is under test is the grouping, not the model.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from effects.application import breakdowns as bd
from effects.application.breakdowns import (
    RecordResult,
    breakdown_checks,
)
from effects.application.half_score_report import HalfReading, half_score_checks
from effects.domain.effect_families import effect_family
from effects.domain.evaluation_report import CheckStatus
from effects.domain.records import LEGALITY_SUBKINDS, LegalityDecision
from effects.domain.strata import Stratum
from effects.infrastructure.shard_io import read_shard
from effects.infrastructure.sidecar_io import SidecarCache

_FIXTURES = Path(__file__).parents[3] / "fixtures" / "effects"


@pytest.fixture(scope="module")
def rows() -> list[RecordResult]:
    return fixture_rows()


def fixture_rows() -> list[RecordResult]:
    """One row per real fixture record, with a deterministic made-up loss."""
    sidecars = SidecarCache({
        "cardsfolder": _FIXTURES / "gen3-sidecars" / "cardsfolder",
        "tokenscripts": _FIXTURES / "gen3-sidecars" / "tokenscripts",
    })
    out = []
    for position, record in enumerate(read_shard(_FIXTURES / "gen3-records.jsonl.gz")):
        text = None
        for key in record.ability or ():
            line = sidecars.line_for(key)
            if line is not None and line.script_text:
                text = line.script_text
                break
        out.append(RecordResult(
            game_id=record.game_id,
            subkind=record.subkind.value if record.subkind else None,
            text=text,
            family=effect_family(record, sidecars),
            random_player=record.random_player,
            what_if=record.what_if,
            losses={"affected": float(position % 3), bd.TOTAL: float(position % 5)},
        ))
    return out


def _row(*, text="t", game="g1", total=1.0, **fields) -> RecordResult:
    losses = {bd.TOTAL: total}
    losses.update({k: v for k, v in fields.items() if k in ("affected", "zone_outcome")})
    rest = {k: v for k, v in fields.items() if k not in losses}
    return RecordResult(
        game_id=game, text=text,
        losses=losses, **rest,
    )


class TestPerText:
    """Scenario 1: per record and as a per-text mean."""

    def test_a_text_with_many_records_weighs_once_in_the_per_text_mean(self):
        rows = [_row(text="common", total=1.0) for _ in range(9)]
        rows.append(_row(text="rare", total=11.0))
        overall = bd.overall(rows)
        assert overall.per_record.means[bd.TOTAL] == pytest.approx(2.0)
        assert overall.per_text.means[bd.TOTAL] == pytest.approx(6.0)
        assert overall.per_text.counts[bd.TOTAL] == 2

    def test_a_field_is_averaged_over_the_records_that_supervise_it(self):
        rows = [_row(zone_outcome=2.0), _row()]
        assert bd.field_means(rows).means["zone_outcome"] == pytest.approx(2.0)
        assert bd.field_means(rows).counts["zone_outcome"] == 1

    def test_a_record_that_supervises_nothing_moves_no_mean_or_count(self):
        """Such a record carries no losses at all (``record_scoring``), so the
        group's total mean and record count read the records that train."""
        trained = [_row(total=3.0), _row(text="u", total=5.0)]
        silent = [RecordResult(game_id="g1", text="t", losses={}) for _ in range(4)]
        for group in (bd.overall(trained), bd.overall([*trained, *silent])):
            assert group.per_record.means[bd.TOTAL] == pytest.approx(4.0)
            assert group.per_record.records == 2
            assert group.per_text.means[bd.TOTAL] == pytest.approx(4.0)
            assert group.per_text.records == 2

    def test_a_group_of_records_that_supervise_nothing_has_no_total(self):
        group = bd.overall([RecordResult(game_id="g1", text="t", losses={})])
        assert bd.TOTAL not in group.per_record.means
        assert group.per_record.records == 0

    def test_records_with_no_text_are_left_out_of_the_per_text_mean(self):
        rows = [_row(text=None, total=9.0), _row(text="x", total=1.0)]
        assert bd.overall(rows).per_text.means[bd.TOTAL] == pytest.approx(1.0)
        assert bd.overall(rows).per_record.means[bd.TOTAL] == pytest.approx(5.0)


class TestRarityAndFamily:
    def test_texts_bucket_by_the_corpus_rarity_table(self):
        rows = [_row(text="seen-once"), _row(text="common")]
        groups = bd.by_rarity_bucket(rows, {"seen-once": 1, "common": 40})
        assert list(groups) == ["1", "20+"]

    def test_a_text_the_table_never_counted_buckets_by_its_own_games(self):
        rows = [_row(text="new", game="g1"), _row(text="new", game="g2"),
                _row(text="new", game="g3")]
        assert list(bd.by_rarity_bucket(rows, {})) == ["2-4"]

    def test_real_records_group_by_their_effect_family(self, rows):
        families = bd.by_family(rows)
        assert len(families) > 3
        assert sum(g.per_record.records for g in families.values()) == len(rows)

    def test_the_mean_over_families_weighs_each_family_once(self):
        rows = [_row(family="Draw", total=1.0) for _ in range(9)]
        rows.append(_row(family="Pump", total=11.0))
        mean = bd.mean_over_families(bd.by_family(rows))
        assert mean.per_record.means[bd.TOTAL] == pytest.approx(6.0)


class TestMemorizationGap:
    """Scenario 2: per family, game-disjoint minus card-disjoint."""

    def test_the_gap_is_game_disjoint_minus_card_disjoint_on_shared_fields(self):
        card = bd.by_family([_row(family="Draw", total=3.0, affected=1.0)])
        game = bd.by_family([_row(family="Draw", total=1.0)])
        gap = bd.memorization_gap(game, card)
        assert gap == {"Draw": {bd.TOTAL: pytest.approx(-2.0)}}

    def test_a_family_in_one_stratum_alone_has_no_gap(self):
        card = bd.by_family([_row(family="Draw")])
        game = bd.by_family([_row(family="Pump")])
        assert bd.memorization_gap(game, card) == {}


class TestPolicyAndDecisionSlices:
    """Scenarios 3 and 4."""

    def test_random_player_records_are_reported_apart(self, rows):
        off = sum(1 for row in rows if row.random_player)
        assert 0 < off < len(rows), "the gen-3 fixture holds both policies"
        groups = bd.policy_slice(rows)
        assert groups[bd.OFF_POLICY].per_record.records == off
        assert groups[bd.ON_POLICY].per_record.records == len(rows) - off

    def test_legality_records_split_into_real_and_what_if(self, rows):
        legality = [r for r in rows if r.subkind in LEGALITY_SUBKINDS]
        assert len(legality) >= 3
        marked = [
            replace(legality[0], what_if=False),
            replace(legality[1], what_if=True),
            replace(legality[2], what_if=None),
        ]
        groups = bd.decision_slice(marked)
        assert groups[LegalityDecision.REAL].per_record.records == 2
        assert groups[LegalityDecision.WHAT_IF].per_record.records == 1

    def test_decision_records_never_enter_the_legality_slice(self, rows):
        decisions = [r for r in rows if r.subkind == "decision"]
        assert decisions
        assert bd.decision_slice(decisions) == {}


class TestWithheldKeyword:
    """Scenario 5: withheld keyword beside trained keywords."""

    def test_records_split_by_whether_they_carry_the_withheld_keyword(self):
        rows = [
            _row(keywords=frozenset({"first_strike"})),
            _row(keywords=frozenset({"flying"})),
            _row(),
        ]
        groups = bd.keyword_slice(rows, "First Strike")
        assert groups[bd.WITHHELD].per_record.records == 1
        assert groups[bd.TRAINED].per_record.records == 1


class TestTheReport:
    def test_every_section_appears_for_a_full_set(self, rows):
        legality = next(r for r in rows if r.subkind in LEGALITY_SUBKINDS)
        card = [*rows, replace(rows[0], random_player=True),
                replace(legality, what_if=False)]
        checks = breakdown_checks(
            {Stratum.CARD_DISJOINT: card, Stratum.GAME_DISJOINT: rows},
            games_by_text={}, withheld_keyword=None,
        )
        names = [check.name for check in checks]
        assert Stratum.CARD_DISJOINT in names
        assert any(name.startswith(f"{Stratum.CARD_DISJOINT} rarity ") for name in names)
        assert any(name.startswith(f"{Stratum.CARD_DISJOINT} family ") for name in names)
        assert f"{Stratum.CARD_DISJOINT} mean over families" in names
        assert any(name.startswith("memorization-gap ") for name in names)
        assert f"{Stratum.CARD_DISJOINT} policy off" in names
        assert f"{Stratum.CARD_DISJOINT} legality real" in names
        assert all(check.status is not CheckStatus.FAIL for check in checks)

    def test_a_set_with_no_random_player_or_real_decision_skips_those_slices(self, rows):
        rows = [replace(row, random_player=False, what_if=True) for row in rows]
        checks = {c.name: c for c in breakdown_checks(
            {Stratum.CARD_DISJOINT: rows, Stratum.GAME_DISJOINT: rows},
            games_by_text={}, withheld_keyword="flying",
        )}
        assert checks[f"{Stratum.CARD_DISJOINT} off-policy"].status is CheckStatus.SKIPPED
        assert checks[f"{Stratum.CARD_DISJOINT} real-decision legality"].status is (
            CheckStatus.SKIPPED
        )

    def test_the_per_text_mean_is_reported_beside_the_per_record_one(self, rows):
        overall = next(
            c for c in breakdown_checks(
                {Stratum.CARD_DISJOINT: rows}, games_by_text={}, withheld_keyword=None,
            ) if c.name == Stratum.CARD_DISJOINT
        )
        assert bd.TOTAL in overall.values and f"text:{bd.TOTAL}" in overall.values


# ── a half's control score ───────────────────────────────────────


class TestHalfScoreChecks:
    def _score(self):
        import math

        from effects.application.control_score import ControlScore, StratumScore

        card = StratumScore(
            {"probes": 0.4, "grids": math.nan, "rule_tests": 0.2, "deviance": 0.1},
            {"probes": {"dies": 0.4}, "grids": {}, "rule_tests": {"704.5f": 0.3, "702.2b": 0.1},
             "deviance": {"affected": 0.1, "zone_outcome": 0.3, "verdict.can_play": 0.5,
                          "created_objects.count": -0.2}},
            {"grids": ("damage",), "rule_tests": ("701.3a",)},
            deviance_errors={"affected": 0.012, "zone_outcome": 0.034, "verdict.can_play": 0.02,
                             "created_objects.count": 0.061})
        game = StratumScore(dict.fromkeys(("probes", "grids", "rule_tests", "deviance"), 0.5),
                            {"rule_tests": {"704.5f": 0.5}})
        return ControlScore({"card-disjoint": card, "game-disjoint": game}, 0.5)

    def test_each_stratum_reports_its_components_and_score(self):
        checks = {c.name: c for c in half_score_checks(
            self._score(), HalfReading("reporting", {"card-disjoint": 40}))}
        card = checks["reporting-half card-disjoint"]
        assert card.values["probes"] == 0.4 and card.values["score"] != card.values["score"]
        assert "40 games" in card.detail and "nothing to score in grids" in card.detail
        assert checks["reporting-half game-disjoint"].values["score"] == pytest.approx(0.5)

    def test_the_rule_tests_are_reported_per_rule_with_the_left_out_named(self):
        checks = {c.name: c for c in half_score_checks(
            self._score(), HalfReading("reporting", {}))}
        rules = checks["rule-tests card-disjoint reporting"]
        assert rules.values == {"704.5f": 0.3, "702.2b": 0.1}
        assert rules.detail.startswith("2 rules scored") and "701.3a" in rules.detail
        assert checks["reporting-half card-disjoint grids"].detail.endswith(
            "1 left out: damage")

    def test_the_deviance_items_of_every_head_are_listed_and_summed_up_by_head(self):
        checks = {c.name: c for c in half_score_checks(
            self._score(), HalfReading("reporting", {}))}
        deviance = checks["reporting-half card-disjoint deviance"]
        assert set(deviance.values) == {"affected", "zone_outcome", "verdict.can_play",
                                        "created_objects.count"}
        assert deviance.detail.startswith("4 items scored")
        assert ("by head: per_entity 0.200 (2), verdict 0.500 (1), "
                "created_objects -0.200 (1)") in deviance.detail
        assert ("; each ±its frozen standard error: per_entity affected 0.100±0.012 "
                "zone_outcome 0.300±0.034 | verdict can_play 0.500±0.020 | "
                "created_objects count -0.200±0.061") in deviance.detail

    def test_the_control_score_sits_beside_the_selection_halfs(self):
        checks = {c.name: c for c in half_score_checks(
            self._score(), HalfReading("reporting", {}, selection_control=0.7))}
        control = checks["reporting-half control"]
        assert control.values == {"control": control.values["control"],
                                  "selection_control": 0.7}
        assert control.status is CheckStatus.REPORTED
