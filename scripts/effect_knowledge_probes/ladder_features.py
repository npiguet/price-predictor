"""The read-out ladder's rung features, from one batched forward pass (FR-080).

Every rung of a board-dependent target (``ladder``) is read off one forward
pass over a stratum's records, a chunk at a time: rungs 0 to 1o from the trunk's
raw input features and the batch's ``e``, rung 2 from the trunk's output at the
item's slot, rung 3 from the head's own prediction there (``readout``). The
features are held on the host, grouped by target into one
:class:`ladder.LadderInput` each, and the probes fit on the cached arrays.

Nothing here does work at import time.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from effect_knowledge_probes import readout
from effect_knowledge_probes.ladder import PROBED_RUNGS, LadderInput, width_vector
from effect_knowledge_probes.vocabulary import Rung, TargetKind


@dataclass
class ExtractedItem:
    """One probe item's features at every rung, and its label."""

    target: str
    label: float
    group: str
    features: dict[Rung, np.ndarray]
    rung3: float
    layers: list[np.ndarray] = field(default_factory=list)
    #: The record the item came from, so a check can group items by record or game.
    record_id: str = ""


def _value_vector(text: str | None) -> np.ndarray:
    from effects.domain.value_targets import VALUE_TARGET_NAMES, value_targets

    width = len(VALUE_TARGET_NAMES)
    if not text:
        return np.zeros(2 * width, dtype=np.float32)
    parsed = value_targets(text)
    values = np.array([v if m else 0.0 for v, m in zip(parsed.values, parsed.mask)])
    return np.concatenate([values, np.array(parsed.mask, dtype=np.float64)]).astype(
        np.float32)


@dataclass
class BatchOutputs:
    """One forward pass over a chunk, on the host: what every rung reads."""

    #: ``(batch, slots, width)`` of the slots' raw input features, every kind.
    slot_features: np.ndarray
    #: The trunk's output per slot.
    hidden: np.ndarray
    #: The batch's encoded ability matrix, one row per text; None when empty.
    e_matrix: np.ndarray | None
    texts: list
    #: The partners' ``e`` by text, encoded beside the batch.
    partner_e: dict


@dataclass
class BatchContext:
    """What every record of a batch is read through: the pass, the batcher, ``e``'s width."""

    outputs: BatchOutputs
    batcher: object
    e_dim: int


def _slot_index(surface) -> tuple[dict[str, int], dict[str, list[int]]]:
    """A surface's slot of each player, and its ability rows by entity."""
    from effects.domain.input_layout import SlotKind

    player_slot: dict[str, int] = {}
    rows_of: dict[str, list[int]] = defaultdict(list)
    for index, slot in enumerate(surface.slots):
        if slot.kind is SlotKind.PLAYER:
            player_slot[slot.player_id] = index
        elif slot.kind is SlotKind.ABILITY and slot.e_row is not None:
            rows_of[slot.entity_id].append(slot.e_row)
    return player_slot, rows_of


def _controller(record, entity_id: str) -> str | None:
    entity = record.state.entity(entity_id)
    return None if entity is None else entity.controller


class ItemFeatureBuilder:
    """The rung features of the items of one record of a batch (FR-080).

    Built once per record from its surface, then asked once per item:
    :meth:`rung0` the trunk's raw inputs with every ``e`` zeroed, :meth:`rung1`
    those plus the acting, own and partner ``e``, :meth:`rung1w` the same with
    each ``e`` a fixed random vector per text, :meth:`rung1o` rung 0 plus the
    script values the item depends on.
    """

    def __init__(self, record, surface, row: int, context: BatchContext) -> None:
        self.record = record
        self.row = row
        self.context = context
        self.outputs = context.outputs
        self.zero_e = np.zeros(context.e_dim, dtype=np.float32)
        self.card_slot = readout.card_slots(surface)
        self.player_slot, self.rows_of = _slot_index(surface)
        self.act = surface.slots[1].e_row
        self.act_text = self.outputs.texts[self.act] if self.act is not None else None
        self._base = self._board()

    # ── what every item shares ──────────────────────────────────────────

    def _raw(self, index: int | None) -> np.ndarray:
        if index is None:
            return np.zeros(self.outputs.slot_features.shape[-1], dtype=np.float32)
        return self.outputs.slot_features[self.row, index]

    def _mean_raw(self, indices: list[int]) -> np.ndarray:
        if not indices:
            return np.zeros(self.outputs.slot_features.shape[-1], dtype=np.float32)
        return self.outputs.slot_features[self.row, indices].mean(axis=0)

    def _board(self) -> np.ndarray:
        """The global and ``[ACT]`` slots, both players and both sides' mean card."""
        owner = self.record.actor_player
        actor_cards = [i for e, i in self.card_slot.items()
                       if _controller(self.record, e) == owner]
        other_cards = [i for e, i in self.card_slot.items()
                       if _controller(self.record, e) != owner]
        players = [self.player_slot.get(owner)] + [
            i for p, i in self.player_slot.items() if p != owner][:1]
        return np.concatenate([
            self._raw(0), self._raw(1), self._raw(players[0]),
            self._raw(players[1] if len(players) > 1 else None),
            self._mean_raw(actor_cards), self._mean_raw(other_cards),
        ])

    def _e(self, row: int) -> np.ndarray:
        matrix = self.outputs.e_matrix
        return matrix[row] if matrix is not None else self.zero_e

    def _pooled(self, entity_id: str, *, width: bool = False) -> np.ndarray:
        rows = self.rows_of.get(entity_id, [])
        if not rows:
            return self.zero_e
        if width:
            return np.mean([width_vector(self.outputs.texts[r], self.context.e_dim)
                            for r in rows], axis=0)
        return np.mean([self._e(r) for r in rows], axis=0)

    def _partner_text(self, item) -> str | None:
        return self.context.batcher.text_of(item.partner) if item.partner is not None else None

    # ── per item ────────────────────────────────────────────────────────

    def slot(self, item) -> int | None:
        """The slot an item is read at: its entity's card, or ``[ACT]``."""
        return self.card_slot.get(item.entity) if item.entity else 1

    def rung0(self, item) -> np.ndarray:
        own = self._raw(self.slot(item) if item.entity else None)
        return np.concatenate([self._base, own])

    def _partner(self, item, *, width: bool) -> np.ndarray:
        text = self._partner_text(item)
        if text is not None:
            return (width_vector(text, self.context.e_dim) if width
                    else self.outputs.partner_e.get(text, self.zero_e))
        if item.partner_entity is not None:
            return self._pooled(item.partner_entity, width=width)
        return self.zero_e

    def rung1(self, item) -> np.ndarray:
        acting = self._e(self.act) if self.act is not None else self.zero_e
        own = self._pooled(item.entity) if item.entity else self.zero_e
        return np.concatenate([self.rung0(item), acting, own,
                               self._partner(item, width=False)])

    def rung1w(self, item) -> np.ndarray:
        acting = (width_vector(self.act_text, self.context.e_dim) if self.act_text
                  else self.zero_e)
        own = self._pooled(item.entity, width=True) if item.entity else self.zero_e
        return np.concatenate([self.rung0(item), acting, own,
                               self._partner(item, width=True)])

    def rung1o(self, item) -> np.ndarray:
        return np.concatenate([self.rung0(item), _value_vector(self.act_text),
                               _value_vector(self._partner_text(item))])


def _note_partner_line(batcher, item, lines: dict) -> None:
    if item.partner is None:
        return
    text = batcher.text_of(item.partner)
    if text and text not in lines:
        lines[text] = batcher.sidecars.line_or_none(item.partner)


def _partner_e(batcher, encoder, chunk, items_by_record) -> dict:
    """The ``e`` of every partner the chunk's items name, encoded beside the batch."""
    partner_lines: dict = {}
    for record in chunk:
        for item in items_by_record.get(record.record_id, ()):
            _note_partner_line(batcher, item, partner_lines)
    if not partner_lines:
        return {}
    rows, extra = batcher.encode_texts(partner_lines, encoder)
    if extra is None:
        return {}
    extra = extra.float().cpu().numpy()
    return {text: extra[row] for text, row in rows.items()}


@dataclass(frozen=True)
class ExtractionOptions:
    """What :func:`extract_features` takes beside the model, records and items."""

    batch_size: int = 32
    per_layer: bool = False
    act_hidden: dict | None = None


class _LayerCapture:
    """Forward hooks on the trunk's layers, when ``--per-layer`` asked for them."""

    def __init__(self, predictor, enabled: bool) -> None:
        self.captured: list = []
        self._hooks = []
        if enabled:
            for layer in predictor.trunk.layers:
                self._hooks.append(layer.register_forward_hook(
                    lambda _m, _i, output: self.captured.append(output.detach())))

    def remove(self) -> None:
        for hook in self._hooks:
            hook.remove()

    def arrays(self) -> list[np.ndarray]:
        return [c.float().cpu().numpy() for c in self.captured]


@dataclass
class _ChunkPass:
    """One chunk's forward pass: the host arrays, the surfaces and the head's reads."""

    host: BatchOutputs
    surfaces: list
    outputs: object
    verdict: object
    layers: list[np.ndarray]


class _Extractor:
    """Reads the items of a batched forward pass, chunk by chunk."""

    def __init__(self, probe_model, items_by_record: dict, options: ExtractionOptions) -> None:
        self.probe_model = probe_model
        self.items_by_record = items_by_record
        self.options = options
        self.capture = _LayerCapture(probe_model.predictor, options.per_layer)

    def forward(self, chunk) -> _ChunkPass:
        import torch

        predictor, encoder = self.probe_model.predictor, self.probe_model.encoder
        batcher = self.probe_model.batcher
        self.capture.captured.clear()
        batch, surfaces, encoded = batcher.build(chunk, encoder)
        hidden = predictor(batch)
        outputs = predictor.per_entity(hidden)
        verdict = predictor.verdict(hidden)
        host = BatchOutputs(
            slot_features=torch.cat(
                [batch.slot_features[k] for k in sorted(batch.slot_features)],
                dim=-1,
            ).float().cpu().numpy(),
            hidden=hidden.float().cpu().numpy(),
            e_matrix=(encoded.matrix.float().cpu().numpy()
                      if encoded.matrix is not None else None),
            texts=encoded.texts,
            partner_e=_partner_e(batcher, encoder, chunk, self.items_by_record),
        )
        return _ChunkPass(host, surfaces, outputs, verdict, self.capture.arrays())

    def chunk_items(self, chunk) -> list[ExtractedItem]:
        done = self.forward(chunk)
        extracted: list[ExtractedItem] = []
        for b, (record, surface) in enumerate(zip(chunk, done.surfaces)):
            extracted += self._record_items(record, surface, b, done)
        return extracted

    def _record_items(self, record, surface, b: int, done: _ChunkPass) -> list[ExtractedItem]:
        context = BatchContext(done.host, self.probe_model.batcher, self.probe_model.e_dim)
        builder = ItemFeatureBuilder(record, surface, b, context)
        act_hidden = self.options.act_hidden
        if act_hidden is not None and builder.act_text is not None:
            act_hidden.setdefault(builder.act_text, []).append(done.host.hidden[b, 1])
        found = []
        for item in self.items_by_record.get(record.record_id, ()):
            slot = builder.slot(item)
            if slot is not None:
                found.append(self._item(builder, item, readout.ReadAt(b, slot), done))
        return found

    @staticmethod
    def _item(builder, item, at: readout.ReadAt, done: _ChunkPass) -> ExtractedItem:
        features = {
            Rung.RAW: builder.rung0(item),
            Rung.E: builder.rung1(item),
            Rung.WIDTH: builder.rung1w(item),
            Rung.VALUES: builder.rung1o(item),
            Rung.TRUNK: done.host.hidden[at.row, at.slot],
        }
        return ExtractedItem(
            target=item.target, label=item.label, group=item.group,
            features={k: v.astype(np.float32) for k, v in features.items()},
            # Rung 3: the head's own prediction for the item.
            rung3=readout.read(item.target, done.outputs, done.verdict, at),
            layers=[layer[at.row, at.slot] for layer in done.layers],
            record_id=item.record_id,
        )


def extract_features(probe_model, records: list, items_by_record: dict,
                     options: ExtractionOptions = ExtractionOptions()) -> list[ExtractedItem]:
    """Every item's rung features, from one batched forward pass over ``records``.

    ``items_by_record`` maps a record id to its probe items (``labels.RecordItem``).
    ``options.act_hidden``, when given, accumulates the trunk's ``[ACT]`` output by
    acting text — the line ladder's rung 2 — from the same pass.
    """
    import torch

    extractor = _Extractor(probe_model, items_by_record, options)
    extracted: list[ExtractedItem] = []
    try:
        with torch.no_grad():
            for start in range(0, len(records), options.batch_size):
                extracted += extractor.chunk_items(records[start : start + options.batch_size])
    finally:
        extractor.capture.remove()
    return extracted


def _layers_of(items: list[ExtractedItem]) -> list[np.ndarray]:
    """The items' per-layer outputs, stacked per layer; none when not captured."""
    if not items[0].layers:
        return []
    return [np.stack([i.layers[d] for i in items]) for d in range(len(items[0].layers))]


def _ladder_input(kind: TargetKind, items: list[ExtractedItem]) -> LadderInput:
    return LadderInput(
        kind=kind,
        y=np.array([i.label for i in items], dtype=np.float64),
        groups=np.array([i.group for i in items], dtype=object),
        features={rung: np.stack([i.features[rung] for i in items])
                  for rung in PROBED_RUNGS},
        rung3=np.array([i.rung3 for i in items], dtype=np.float64),
        layers=_layers_of(items),
    )


def by_target(extracted: list[ExtractedItem]) -> dict[str, list[ExtractedItem]]:
    """The extracted items grouped by target, each target in the order first met."""
    grouped: dict[str, list[ExtractedItem]] = defaultdict(list)
    for item in extracted:
        grouped[item.target].append(item)
    return grouped


def ladder_inputs(extracted: list[ExtractedItem], kinds: dict[str, TargetKind]) -> dict:
    """Group extracted items into one :class:`ladder.LadderInput` per target."""
    return {target: _ladder_input(kinds[target], items)
            for target, items in by_target(extracted).items()}
