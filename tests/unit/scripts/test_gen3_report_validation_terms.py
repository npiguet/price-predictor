"""The gen-3 report's per-term validation rows and per-item deviance rows."""

from __future__ import annotations

from effect_gen3_report.build_deviance_items import item_rows
from effect_gen3_report.build_validation_terms import ScoredPass, by_term, head_of, term_rows

from effects.domain.loss_denominators import LossDenominators


def _denominators() -> LossDenominators:
    return LossDenominators.of(
        {"per_entity": {"gate": 0.5, "life_delta": 0.01},
         "created_objects": {"present": 0.2}},
        floor=0.04,
    )


def test_terms_are_keyed_as_the_loss_parts_name_them():
    keyed = by_term({"per_entity": {"gate": 1.0}, "verdict": {"can_play": 2.0}})
    assert keyed == {"gate": 1.0, "verdict.can_play": 2.0}
    assert head_of("gate") == "per_entity"
    assert head_of("created_objects.subtype_food") == "created_objects"


def test_unvaried_terms_fold_into_one_row_per_head_and_shares_sum_to_the_total():
    losses = {"gate": 0.25, "life_delta": 0.02, "power_delta": 0.004,
              "created_objects.present": 0.1, "created_objects.subtype_food": 0.008}
    constants = {"gate": 0.6, "life_delta": 0.03, "created_objects.present": 0.15}
    # gate / 0.5 + life_delta / 0.04 (the floor) + created_objects.present / 0.2,
    # and the unvaried power_delta and subtype_food each over the floor.
    total = 0.5 + 0.5 + 0.5 + 0.1 + 0.2
    rows = term_rows(ScoredPass("card-disjoint", 7, total, losses), constants,
                     _denominators())
    by_name = {row["term"]: row for row in rows}
    assert set(by_name) == {"total", "gate", "life_delta", "created_objects.present",
                            "per_entity.unvaried", "created_objects.unvaried"}
    assert by_name["life_delta"]["denominator"] == 0.04
    assert by_name["per_entity.unvaried"]["share"] == 0.1
    assert by_name["created_objects.unvaried"]["loss"] == 0.008
    assert abs(sum(row["share"] for row in rows if row["term"] != "total") - total) < 1e-9
    assert all(row["epoch"] == 7 and row["stratum"] == "card-disjoint" for row in rows)


def test_deviance_items_are_one_row_each():
    rows = item_rows(12, {"game-disjoint": {"created_objects.present": -0.5},
                          "card-disjoint": {"gate": 0.25, "verdict.can_play": 0.75}})
    assert [(row["stratum"], row["item"], row["explained"]) for row in rows] == [
        ("card-disjoint", "gate", 0.25), ("card-disjoint", "verdict.can_play", 0.75),
        ("game-disjoint", "created_objects.present", -0.5)]
