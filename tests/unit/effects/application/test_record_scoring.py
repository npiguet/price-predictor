"""The breakdowns' per-record losses.

Each record is scored on its own, by the trainer's own loss over a batch of
one, so the breakdowns cannot drift from what training minimized.
"""

from __future__ import annotations

import pytest

from tests.unit.effects.batch_builders import make_entity_targets


class TestPerRecordLosses:
    """``score_records``' per-record rows sum the trainer's own loss terms."""

    def test_a_record_s_total_is_the_per_entity_loss_of_that_record_alone(self):
        import torch

        from effects.application.breakdowns import TOTAL
        from effects.application.record_scoring import _ChunkOutputs, _record_losses
        from effects.domain.effect_losses import EntityLossScoring, per_entity_loss
        from effects.domain.output_layout import (
            DISPERSED_FIELDS,
            PER_ENTITY_FIELDS,
            PER_ENTITY_WIDTH,
        )

        torch.manual_seed(0)
        dispersion = torch.zeros(len(DISPERSED_FIELDS))
        fields = PER_ENTITY_FIELDS
        outputs = torch.randn(2, 3, PER_ENTITY_WIDTH)
        affected_target = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
        targets = make_entity_targets(affected_target, {
            spec.name: torch.zeros(
                (2, 3, spec.arity) if spec.type.per_member else (2, 3)
            )
            for spec in fields
        }, mask)
        for row in range(2):
            alone = make_entity_targets(
                affected_target[row : row + 1], targets.fields.select(slice(row, row + 1)),
                mask[row : row + 1],
            )
            expected, _ = per_entity_loss(
                outputs[row : row + 1], alone,
                EntityLossScoring(fields=fields, log_dispersion=dispersion),
            )
            losses = _record_losses(row, _ChunkOutputs(outputs, targets, fields, dispersion))
            assert losses[TOTAL] == pytest.approx(float(expected), rel=1e-5)

    def test_a_record_with_nothing_affected_supervises_only_the_affected_output(self):
        import torch

        from effects.application.breakdowns import TOTAL
        from effects.application.record_scoring import _ChunkOutputs, _record_losses
        from effects.domain.output_layout import (
            DISPERSED_FIELDS,
            PER_ENTITY_FIELDS,
            PER_ENTITY_WIDTH,
        )

        outputs = torch.zeros(1, 2, PER_ENTITY_WIDTH)
        losses = _record_losses(0, _ChunkOutputs(
            outputs, make_entity_targets(torch.zeros(1, 2)), PER_ENTITY_FIELDS,
            torch.zeros(len(DISPERSED_FIELDS)),
        ))
        assert set(losses) == {"affected", TOTAL}

    def test_a_record_that_trains_no_affected_output_has_no_affected_key(self):
        """A playability record with no supervised field scores no affected
        output: its
        result names no term and no total, so no breakdown mean or count reads
        a zero it never trained."""
        import torch

        from effects.application.breakdowns import TOTAL
        from effects.application.record_scoring import _ChunkOutputs, _record_losses
        from effects.domain.entity_field_targets import EntityTargetBatch
        from effects.domain.output_layout import (
            DISPERSED_FIELDS,
            PER_ENTITY_FIELDS,
            PER_ENTITY_WIDTH,
        )

        plain = make_entity_targets(torch.zeros(2, 2))
        targets = EntityTargetBatch(
            plain.affected_target, plain.fields, plain.mask, plain.index, torch.tensor([0.0, 1.0]),
        )
        outputs = torch.randn(2, 2, PER_ENTITY_WIDTH)
        dispersion = torch.zeros(len(DISPERSED_FIELDS))
        playability = _record_losses(
            0, _ChunkOutputs(outputs, targets, PER_ENTITY_FIELDS, dispersion),
        )
        trained = _record_losses(
            1, _ChunkOutputs(outputs, targets, PER_ENTITY_FIELDS, dispersion),
        )
        assert playability == {}
        assert TOTAL not in playability
        assert "affected" in trained

    def test_every_term_equals_the_masked_sum_over_that_record(self):
        """Each reported term, not only the total, is the affected BCE over the real
        entities plus each field's loss over the target-affected ones (a
        legality field's over the real ones) — the same numbers a hand-masked
        sum gives, on targets that are not all zero."""
        import torch
        from torch.nn import functional

        from effects.application.breakdowns import TOTAL
        from effects.application.record_scoring import _ChunkOutputs, _record_losses
        from effects.domain.effect_losses import field_loss
        from effects.domain.output_layout import (
            AFFECTED_INDEX,
            DISPERSED_FIELDS,
            DISPERSION_INDEX,
            FIELD_SLICES,
            PER_ENTITY_FIELDS,
            PER_ENTITY_WIDTH,
            FieldType,
        )

        generator = torch.Generator().manual_seed(3)
        dispersion = torch.linspace(-1.0, 3.0, len(DISPERSED_FIELDS))
        fields = PER_ENTITY_FIELDS
        outputs = torch.randn(3, 4, PER_ENTITY_WIDTH, generator=generator)
        affected_target = torch.tensor([
            [1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
        ])
        mask = torch.tensor([
            [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0],
        ])

        def target(spec):
            match spec.type:
                case FieldType.MULTI_BINARY:
                    return torch.randint(0, 2, (3, 4, spec.arity), generator=generator)
                case FieldType.SPLIT:
                    return torch.randint(0, 3, (3, 4, spec.arity), generator=generator)
                case FieldType.CATEGORICAL:
                    return torch.randint(0, spec.arity, (3, 4), generator=generator)
                case FieldType.SIGNED_DELTA:
                    return torch.randint(-3, 4, (3, 4), generator=generator)
                case FieldType.COUNT:
                    return torch.randint(0, 5, (3, 4), generator=generator)
            return torch.randint(0, 2, (3, 4), generator=generator)

        values = {spec.name: target(spec).float() for spec in fields}
        targets = make_entity_targets(affected_target, values, mask)
        for row in range(3):
            real = mask[row].bool()
            affected = real & affected_target[row].bool()
            expected = {"affected": float(functional.binary_cross_entropy_with_logits(
                outputs[row, :, AFFECTED_INDEX][real], affected_target[row][real], reduction="sum",
            ))}
            for spec in fields:
                # A legality field trains affected or not (root spec 11.4).
                where = affected if spec.affected_only else real
                if not bool(where.any()):
                    continue
                start, end = FIELD_SLICES[spec.name]
                expected[spec.name] = float(field_loss(
                    spec, outputs[row, :, start:end][where],
                    values[spec.name][row][where],
                    log_dispersion=(
                        dispersion[DISPERSION_INDEX[spec.name]]
                        if spec.type.has_magnitude else None
                    ),
                ))
            losses = _record_losses(row, _ChunkOutputs(outputs, targets, fields, dispersion))
            assert set(losses) == {*expected, TOTAL}
            for name, value in expected.items():
                assert losses[name] == pytest.approx(value, rel=1e-6, abs=1e-6), name
            assert losses[TOTAL] == pytest.approx(sum(expected.values()), rel=1e-6)

