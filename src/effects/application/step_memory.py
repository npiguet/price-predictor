"""How much GPU memory a training step will need, estimated on the host from
its prepared tensors before any of them reaches the device (``--halve-steps-over-gib``).

The estimate is a weighted sum of the step's memory drivers (:class:`StepSize`),
each weighed by the bytes of activations a unit of it keeps for backward
(:meth:`EncoderShape.term_bytes`): the encoder's padded positions, which the
MLM copy doubles, the trunk's slots and slot pairs, the per-entity head's
entities and the relation triples. The weights come from the layers' shapes,
the run's own encoder depth and width among them, not from a measurement;
``scripts/measure_step_memory.py`` fits the measured peaks against the
estimate and against each term, which is what a threshold is read from.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields

from effects.application.device_step import DeviceStep
from effects.application.text_staging import padded_positions
from effects.domain.aux_heads import Head
from effects.domain.effect_predictor import TRUNK_D_MODEL, TRUNK_N_HEADS, TRUNK_N_LAYERS
from effects.domain.output_layout import PER_ENTITY_WIDTH

#: Bytes a transformer layer keeps for backward per position and model
#: dimension, attention scores aside, in 16-bit activations (Korthikanti et
#: al., 2022, "Reducing Activation Recomputation in Large Transformer Models").
LAYER_BYTES_PER_DIMENSION = 34

#: Bytes the trunk keeps per slot pair, head and layer: the scores, the
#: relation bias, the softmax and its dropout mask and output.
PAIR_BYTES_PER_HEAD = 7


@dataclass(frozen=True)
class StepSize:
    """One training step's memory drivers, read off its prepared tensors."""

    #: Padded positions over the encoder's passes, the MLM copy's included.
    encoder_positions: int
    #: Records times the collated slots.
    slots: int
    #: Records times the collated slots squared: the trunk's attention.
    slot_pairs: int
    #: Records times the collated entities: the per-entity head's rows.
    entities: int
    #: Relation triples.
    relations: int

    @classmethod
    def of(cls, step: DeviceStep) -> StepSize:
        """``step``'s drivers, a whole step's or a piece's."""
        texts = step.batch.staged.encoder_inputs
        positions = 0 if texts is None else padded_positions(texts["attention_mask"])
        if Head.MLM in step.heads:
            positions += padded_positions(step.heads[Head.MLM].inputs["attention_mask"])
        inputs = step.batch.inputs
        records, slots = inputs.attention_mask.shape
        relations = inputs.relations
        return cls(
            encoder_positions=positions,
            slots=records * slots,
            slot_pairs=records * slots * slots,
            entities=int(step.targets.mask.numel()),
            relations=0 if relations is None else int(relations.shape[0]),
        )

    def terms(self) -> dict[str, int]:
        """The drivers by name, in :meth:`EncoderShape.term_bytes` order."""
        return {spec.name: value for spec, value in zip(fields(self), astuple(self))}

    def estimate(self, encoder: EncoderShape) -> float:
        """The activations the step keeps for backward under ``encoder``, in
        GiB: the number ``--halve-steps-over-gib`` is compared with."""
        return step_memory_estimate(self.terms(), encoder)


@dataclass(frozen=True)
class EncoderShape:
    """The run's ability encoder, ``--encoder-layers`` deep and
    ``--encoder-d-model`` wide: the encoder's term grows with both, so an
    estimate read at the default shape would pass a deeper encoder's steps
    whole that do not fit. The trunk's shape is fixed."""

    layers: int
    d_model: int

    @classmethod
    def of(cls, config) -> EncoderShape:
        """``config``'s (a ``TrainEffectModelConfig``'s) encoder."""
        return cls(layers=config.encoder_layers, d_model=config.encoder_d_model)

    def term_bytes(self) -> dict[str, float]:
        """Each driver's bytes per unit, in :class:`StepSize` order."""
        return {
            "encoder_positions": LAYER_BYTES_PER_DIMENSION * self.d_model * self.layers,
            **_TRUNK_TERM_BYTES,
        }


#: The trunk's and the heads' drivers' bytes per unit, from their fixed shapes.
_TRUNK_TERM_BYTES: dict[str, float] = {
    "slots": LAYER_BYTES_PER_DIMENSION * TRUNK_D_MODEL * TRUNK_N_LAYERS,
    "slot_pairs": PAIR_BYTES_PER_HEAD * TRUNK_N_HEADS * TRUNK_N_LAYERS,
    # The head's bf16 outputs, their float32 copy and the loss's terms.
    "entities": 12 * PER_ENTITY_WIDTH,
    # Each triple's picked score and attention weight, per head and layer.
    "relations": 8 * TRUNK_N_HEADS * TRUNK_N_LAYERS,
}


def step_memory_estimate(terms: dict[str, int], encoder: EncoderShape) -> float:
    """``terms`` (:meth:`StepSize.terms`) weighed by ``encoder``'s
    :meth:`EncoderShape.term_bytes`, in GiB."""
    weights = encoder.term_bytes()
    return sum(weights[name] * value for name, value in terms.items()) / 2 ** 30


@dataclass
class EpochMemory:
    """An epoch's training steps by GPU memory: how many were split, the
    allocator's peak over the unsplit ones and over the split ones (bytes),
    the most it reserved, and the largest estimate an unsplit step had, so
    the margin under ``--halve-steps-over-gib`` shows. The peaks stay 0 off CUDA."""

    split: int = 0
    unsplit_peak: int = 0
    split_peak: int = 0
    reserved_peak: int = 0
    largest_unsplit_estimate: float | None = None

    def add(self, *, split: bool, estimate: float, peaks: tuple[int, int] | None) -> None:
        """One step: whether it was split, its estimate, and its peak
        ``(allocated, reserved)`` bytes, None off CUDA."""
        allocated, reserved = peaks or (0, 0)
        self.reserved_peak = max(self.reserved_peak, reserved)
        if split:
            self.split += 1
            self.split_peak = max(self.split_peak, allocated)
            return
        self.unsplit_peak = max(self.unsplit_peak, allocated)
        if self.largest_unsplit_estimate is None or estimate > self.largest_unsplit_estimate:
            self.largest_unsplit_estimate = estimate
