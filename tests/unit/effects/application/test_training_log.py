"""The trainer's log lines: what each section says and in what order, and
reading the epoch summaries back."""

from __future__ import annotations

import math

from effects.application.shard_plan import NO_TEXT_BUCKET
from effects.application.training_log import (
    format_floor,
    format_norms,
    format_parts,
    format_shares,
    parse_epoch_summaries,
)
from effects.domain.rarity import RARITY_BUCKETS


class TestProgressFormatting:
    """The within-shard progress line's two optional sections."""

    def test_gradient_norms_render_per_group(self):
        line = format_norms({"encoder": 0.8412, "predictor": 1.9733})
        assert "encoder 0.84" in line
        assert "predictor 1.97" in line

    def test_no_gradient_section_before_the_first_clip(self):
        assert format_norms({}) == ""

    def test_field_terms_are_ordered_largest_first(self):
        """A blow-up is one field carrying the loss; name order buries it."""
        line = format_parts({"affected": 0.41, "zone": 0.63, "pt": 0.28})
        assert line.index("zone") < line.index("affected") < line.index("pt")

    def test_no_field_section_when_the_batch_reported_none(self):
        assert format_parts({}) == ""


class TestExplainedDeviance:
    """The card-disjoint breakdown says how far each head beat a constant.

    A field's loss is a number in nats with no scale of its own, so the epoch
    line carries `1 - loss/floor` beside it: zero is the base rate, negative is
    worse than predicting it (FR-127c).
    """

    def test_each_field_carries_its_explained_deviance(self):
        line = format_parts(
            {"affected": 2.878, "damage_taken": 0.761},
            floor={"affected": 3.105, "damage_taken": 1.902},
        )
        assert line == "\n  fields: affected 2.878 (7%), damage_taken 0.761 (60%)"

    def test_the_largest_term_still_comes_first(self):
        line = format_parts(
            {"damage_taken": 0.761, "affected": 2.878},
            floor={"affected": 3.105, "damage_taken": 1.902},
        )
        assert line.index("affected") < line.index("damage_taken")

    def test_a_head_worse_than_the_constant_reads_negative(self):
        line = format_parts({"affected": 4.0}, floor={"affected": 2.0})
        assert "affected 4.000 (-100%)" in line

    def test_a_field_with_no_deviance_to_explain_reads_not_applicable(self):
        """A field whose targets never vary has nothing for a head to beat."""
        line = format_parts({"types_gained": 0.0}, floor={"types_gained": 0.0})
        assert "types_gained 0.000 (n/a)" in line

    def test_a_field_whose_loss_is_not_finite_reads_not_applicable(self):
        """``round(nan)`` raises; a blown-up field is logged, not raised on."""
        line = format_parts({"a": math.nan, "b": math.inf, "c": -math.inf},
                            floor={"a": 2.0, "b": 2.0, "c": 2.0})
        assert "a nan (n/a)" in line
        assert "b inf (n/a)" in line
        assert "c -inf (n/a)" in line

    def test_the_per_shard_training_breakdown_is_unchanged(self):
        assert format_parts({"affected": 2.0}) == "\n  fields: affected 2.000"

    def test_the_floor_is_logged_largest_first(self):
        assert format_floor(
            {"damage_taken": 1.902, "affected": 3.105},
        ) == "affected 3.105, damage_taken 1.902"


class TestEpochShares:
    """FR-055: the share of trained records per rarity bucket and family."""

    def test_shares_are_reported_in_bucket_order(self):
        line = format_shares(
            {"20+": 1, "1": 3, NO_TEXT_BUCKET: 4}, (*RARITY_BUCKETS, NO_TEXT_BUCKET),
        )
        assert line == "1 37.5%, 20+ 12.5%, no-text 50.0%"


def _epoch_line(epoch: int, card: float, parts: str = "") -> str:
    return (f"12:00:00 epoch {epoch} | train 4.0311 | card-disjoint {card:.4f} | "
            f"game-disjoint 2.6789 | affected F1 0.824 | zone acc 0.978 | deviance 0.014{parts}")


class TestEpochSummaries:
    """Reading a training log's epoch summaries back."""

    def test_reads_the_summary_and_the_fields_breakdown_written_beneath_it(self) -> None:
        parts = format_parts({"affected": 1.265, "poison_delta": 0.096, "never_varies": 0.001},
                             {"affected": 4.0, "poison_delta": 0.08, "never_varies": 0.0})
        [summary] = parse_epoch_summaries(_epoch_line(5, 2.9648, parts).splitlines())

        assert (summary.epoch, summary.train, summary.card_disjoint, summary.game_disjoint) == (
            5, 4.0311, 2.9648, 2.6789)
        assert (summary.affected_f1, summary.zone_accuracy, summary.deviance) == (
            0.824, 0.978, 0.014)
        assert summary.fields == {"affected": (1.265, 68.0), "poison_delta": (0.096, -20.0),
                                  "never_varies": (0.001, None)}

    def test_a_resumed_epoch_keeps_the_line_logged_after_the_restart(self) -> None:
        lines = [_epoch_line(1, 3.0), _epoch_line(2, 2.9), "resuming from epoch 1",
                 _epoch_line(2, 2.8), _epoch_line(3, 2.7)]

        summaries = parse_epoch_summaries(lines)

        assert [(s.epoch, s.card_disjoint) for s in summaries] == [(1, 3.0), (2, 2.8), (3, 2.7)]
        assert all(s.fields == {} for s in summaries)

    def test_a_shard_line_is_not_an_epoch_summary(self) -> None:
        line = "epoch 3 | shard 1/40 a.jsonl.gz | 2000 records | 50 steps | loss 4.1000"

        assert parse_epoch_summaries([line]) == []


class TestEpochSummariesOfBadEpochs:
    """An epoch worse than the constant or with a NaN loss is still an epoch."""

    def test_a_negative_deviance_is_kept(self) -> None:
        line = _epoch_line(1, 3.0).replace("deviance 0.014", "deviance -0.123")

        [summary] = parse_epoch_summaries([line])

        assert summary.deviance == -0.123

    def test_a_nan_loss_is_kept(self) -> None:
        line = _epoch_line(2, 3.0).replace("game-disjoint 2.6789", "game-disjoint nan")

        [summary] = parse_epoch_summaries([line])

        assert summary.epoch == 2 and math.isnan(summary.game_disjoint)

    def test_a_non_finite_field_loss_is_kept_with_no_deviance(self) -> None:
        parts = format_parts({"damage_taken": math.nan, "affected": math.inf, "zone": 1.0},
                             {"damage_taken": 2.0, "affected": 2.0, "zone": 2.0})

        [summary] = parse_epoch_summaries(_epoch_line(1, 3.0, parts).splitlines())

        assert math.isnan(summary.fields["damage_taken"][0])
        assert summary.fields["damage_taken"][1] is None
        assert summary.fields["affected"] == (math.inf, None)
        assert summary.fields["zone"] == (1.0, 50.0)

    def test_the_non_finite_readings_line_is_not_a_summary(self) -> None:
        line = "epoch 3 | non-finite readings: card-disjoint 0 | game-disjoint 3"

        assert parse_epoch_summaries([line]) == []

    def test_the_deviance_lines_are_no_summary_and_leave_the_epochs_fields(self) -> None:
        from effects.application.control_score import ControlScore, StratumScore
        from effects.application.run_reporter import format_deviance, format_deviance_items

        card = StratumScore({}, {"deviance": {"affected": -0.25, "verdict.can_play": 0.5}},
                            deviance_errors={"affected": 0.01, "verdict.can_play": 0.02})
        control = ControlScore({"card-disjoint": card, "game-disjoint": card}, 0.5)
        parts = format_parts({"affected": 1.0}, {"affected": 2.0})
        lines = [*_epoch_line(4, 3.0, parts).splitlines(),
                 *(f"12:00:01 epoch 4 | {line}"
                   for line in [format_deviance(control), *format_deviance_items(control)])]

        [summary] = parse_epoch_summaries(lines)

        assert (summary.epoch, summary.card_disjoint) == (4, 3.0)
        assert summary.fields == {"affected": (1.0, 50.0)}
        assert parse_epoch_summaries(lines[2:]) == []
