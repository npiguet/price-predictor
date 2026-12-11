"""Ability texts to the encoder's inputs, and the encoder pass over them.

The stager draws only from the generator it is handed, so a step's draws
follow its place in the run wherever it is prepared. A training step's MLM
copy of the same inputs (``mlm_masking``) is encoded in the same passes
(:func:`encode_with_copy`).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import torch

from effects.application.line_preparation import (
    EncodedLine,
    TruncationLog,
    collate_lines,
    prepare_line,
)
from effects.domain.ability_encoder import AbilityEncoder, EncoderInputs
from effects.domain.ability_tokenizer import (
    INFERENCE_KEYWORD_EXPAND_P,
    AbilityTokenizer,
    KeywordSampling,
    Surface,
    withheld_keyword_tokens,
)
from effects.domain.baselines import BaselineMasks, taxonomy_vector
from effects.domain.line_text import encoding_role_spans
from effects.domain.provenance import SidecarLine
from effects.infrastructure.torch_device import pinned

#: Padded positions (texts times their group's longest) per length-sorted
#: encoder pass. Padded to the batch's longest instead, one 512-token chain
#: makes every line cost 512 positions and the saved activations overrun the
#: 8 GB card. Budgeted in positions rather than texts, a step's hundreds of
#: short texts share a few passes: a pass costs the host the same whatever
#: its size, and a step of about 600 texts made some 40 passes of 32 texts,
#: the GPU idle between them. 4096 cuts a real step to about 5 passes (and 5
#: more for the MLM pass) at the padding 32 texts gave; a larger budget
#: groups texts of more different lengths and pads more.
ENCODE_POSITIONS = 4096


def _length_chunks(attention_mask: torch.Tensor) -> list[tuple[torch.Tensor, int]]:
    """``(rows, width)`` per encoder pass, on the host: rows sorted by length,
    each group as many as fit :data:`ENCODE_POSITIONS` padded to its longest
    (one text alone when it does not)."""
    lengths = attention_mask.sum(dim=1)
    order = torch.argsort(lengths, stable=True)
    widths = lengths[order].tolist()
    chunks: list[tuple[torch.Tensor, int]] = []
    start = 0
    for end, width in enumerate(widths):
        if end > start and (end - start + 1) * width > ENCODE_POSITIONS:
            chunks.append((order[start:end], int(widths[end - 1])))
            start = end
    chunks.append((order[start:], int(widths[-1])))
    return chunks


def _on_device(inputs: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    """``inputs`` copied to ``device`` whole, so each group's rows are picked
    there. Picked on the host, a group is a fresh tensor in pageable memory,
    and its copy holds the host until the GPU has run everything queued
    before it: the next group could not be issued while this one runs."""
    return {key: value.to(device, non_blocking=True) for key, value in inputs.items()}


def _device_rows(chunks: list[tuple[torch.Tensor, int]], device) -> list[torch.Tensor]:
    """Each group's rows on ``device``, from one copy of their order out of
    page-locked memory."""
    order = torch.cat([rows for rows, _ in chunks])
    if torch.device(device).type == "cuda":
        order = order.pin_memory()
    order = order.to(device, non_blocking=True)
    return list(order.split([rows.numel() for rows, _ in chunks]))


def _encode_rows(
    encoder: AbilityEncoder, inputs: dict[str, torch.Tensor], rows: torch.Tensor, width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``encoder`` over one ``(rows, width)`` group of ``inputs``, both on the
    encoder's device. Cut to the width before the rows are picked, so the
    group is a compact tensor: the compiled encoder is specialised to its
    inputs' layout as well as their shapes."""
    return encoder(EncoderInputs(**{
        key: value[:, :width].index_select(0, rows) for key, value in inputs.items()
    }))


def _padded_tokens(
    rows: list[torch.Tensor], outputs: list[torch.Tensor], width: int,
) -> torch.Tensor:
    """Each group's token outputs in the inputs' row order, padded to the
    batch's ``width``."""
    full = outputs[0].new_zeros(
        (sum(group.numel() for group in rows), width, outputs[0].shape[-1]),
    )
    for group, tokens in zip(rows, outputs):
        full[group, :tokens.shape[1]] = tokens
    return full


def encode_by_length(
    encoder: AbilityEncoder, inputs: dict[str, torch.Tensor], device,
    *, hidden: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``encoder(**inputs)`` in length-sorted groups, in the inputs' row order.

    Padding is masked out of attention, so grouping changes no output. With
    ``hidden`` the token outputs come back padded to the batch's width; what
    sits at a padding position is unspecified.
    """
    chunks = _length_chunks(inputs["attention_mask"])
    on_device = _on_device(inputs, device)
    if len(chunks) == 1:
        vectors, tokens = encoder(EncoderInputs(**on_device))
        return vectors, tokens if hidden else None
    rows = _device_rows(chunks, device)
    results = [_encode_rows(encoder, on_device, group, width)
               for group, (_, width) in zip(rows, chunks)]
    vectors = _in_row_order(rows, [v for v, _ in results])
    if not hidden:
        return vectors, None
    width = inputs["attention_mask"].shape[1]
    return vectors, _padded_tokens(rows, [t for _, t in results], width)


def encode_with_copy(
    encoder: AbilityEncoder, inputs: dict[str, torch.Tensor],
    copy: dict[str, torch.Tensor], device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``encoder`` over a batch's ``inputs`` and a ``copy`` of them as long
    row by row (the MLM pass's, some tokens masked), each length-sorted group
    of texts in one pass with its copies: the texts' vectors in row order,
    and the copy's token outputs padded to the batch's width (unspecified at
    a padding position).

    One pass where two passes would do the same work: a pass costs the host
    the same whatever its size, and the GPU waits on the host.
    """
    chunks = _length_chunks(inputs["attention_mask"])
    rows = _device_rows(chunks, device)
    on_device, copy_on_device = _on_device(inputs, device), _on_device(copy, device)
    vectors, tokens = [], []
    for group, (_, width) in zip(rows, chunks):
        batch = {
            key: torch.cat([
                on_device[key][:, :width].index_select(0, group),
                copy_on_device[key][:, :width].index_select(0, group),
            ])
            for key in inputs
        }
        encoded, hidden = encoder(EncoderInputs(**batch))
        vectors.append(encoded[:group.numel()])
        tokens.append(hidden[group.numel():])
    width = inputs["attention_mask"].shape[1]
    return _in_row_order(rows, vectors), _padded_tokens(rows, tokens, width)


def _in_row_order(rows: list[torch.Tensor], vectors: list[torch.Tensor]) -> torch.Tensor:
    """Each group's vectors, concatenated, back in the inputs' row order;
    ``rows`` on the vectors' device."""
    order = torch.cat(rows)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return torch.cat(vectors).index_select(0, inverse)


# ── the encoder's inputs ────────────────────────────────────────────────


@dataclass
class StagedTexts:
    """A batch's unique texts, staged for whatever produces their ``e``.

    At most one of ``encoder_inputs`` and ``taxonomy_vectors`` is set;
    neither, for the ``identity`` baseline.
    """

    #: Each text's row of the batch's ``e`` matrix.
    rows: dict[str, int]
    #: Empty for the two baselines that never reach the encoder.
    prepared: list[EncodedLine]
    #: None when the encoder is not called.
    encoder_inputs: dict[str, torch.Tensor] | None
    #: The ``taxonomy`` baseline's hashed ``e``, which no encoder computes.
    taxonomy_vectors: torch.Tensor | None

    @property
    def ordered(self) -> list[str]:
        """The texts in matrix-row order."""
        return sorted(self.rows, key=self.rows.__getitem__)

    def pin(self) -> None:
        self.encoder_inputs = pinned(self.encoder_inputs)
        self.taxonomy_vectors = pinned(self.taxonomy_vectors)


@dataclass(frozen=True)
class StageInputs:
    """What one staging draws on besides the texts: the variant's masks and
    ``e`` width, the generator, and how a truncated text is named."""

    masks: BaselineMasks
    e_dim: int
    rng: random.Random
    keys_of: Callable[[str], list]


@dataclass(frozen=True)
class TextStager:
    """Ability texts to encoder inputs, the one way every caller agrees on."""

    tokenizer: AbilityTokenizer
    surface: Surface
    withhold_keyword: str | None = None
    keyword_expand_p: float = 0.0
    truncations: TruncationLog | None = None

    @classmethod
    def for_inference(
        cls, tokenizer: AbilityTokenizer, surface: Surface, *,
        withhold_keyword: str | None, truncations: TruncationLog | None = None,
    ) -> TextStager:
        """The stager every pass outside a training step encodes through:
        validation, evaluation and the cache. Expansion at the inference
        probability, so two passes read one text alike; the withheld keyword
        stays withheld, being a split rather than an augmentation."""
        return cls(
            tokenizer, surface, withhold_keyword=withhold_keyword,
            keyword_expand_p=INFERENCE_KEYWORD_EXPAND_P, truncations=truncations,
        )

    def stage(self, texts: Mapping[str, SidecarLine], *, draw: StageInputs) -> StagedTexts:
        """``texts`` (each to its sidecar line) staged for this variant;
        ``draw.keys_of`` names a truncated text by the keys that resolved to it."""
        masks = draw.masks
        if not texts:
            return StagedTexts({}, [], None, None)
        ordered = sorted(texts)
        rows = {text: row for row, text in enumerate(ordered)}
        if masks.identity_embedding:
            return StagedTexts(rows, [], None, None)
        if masks.taxonomy_embedding:
            return StagedTexts(rows, [], None, _taxonomy_vectors(ordered, texts, draw.e_dim))
        prepared = self.prepare_texts(
            ordered, texts, rng=draw.rng, keys_of=draw.keys_of,
        )
        return StagedTexts(
            rows, prepared, collate_lines(prepared, self.tokenizer.pad_id), None,
        )

    def prepare_texts(
        self, ordered: list[str], lines_of: Mapping[str, SidecarLine], *,
        rng: random.Random, keys_of: Callable[[str], list],
    ) -> list[EncodedLine]:
        """Each text through :meth:`prepare`, with the role spans of its
        sidecar line in ``lines_of``."""
        return [
            self.prepare(
                text, encoding_role_spans(lines_of.get(text), text, self.surface),
                rng=rng, keys_of=keys_of,
            )
            for text in ordered
        ]

    def prepare(
        self, text: str, role_spans: tuple, *, rng: random.Random,
        keys_of: Callable[[str], list],
    ) -> EncodedLine:
        """One text tokenized with ``role_spans`` and its keywords expanded; a
        truncation is reported under ``keys_of(text)``."""
        tokens = self.tokenizer.encoding_tokens(
            text, withheld=withheld_keyword_tokens(self.withhold_keyword),
            role_spans=role_spans,
            sampling=KeywordSampling(probability=self.keyword_expand_p, rng=rng),
        )
        line = prepare_line(self.tokenizer, tokens)
        if line.truncated and self.truncations is not None:
            self.truncations.note(text, keys_of(text))
        return line


def _taxonomy_vectors(
    ordered: list[str], lines: Mapping[str, SidecarLine | None], e_dim: int,
) -> torch.Tensor:
    """The taxonomy baseline's stand-in for ``e``: the hash embedding its cache
    writes, so the trained baseline and its cache agree."""
    rows = np.stack([taxonomy_vector(lines[text], e_dim) for text in ordered])
    return torch.from_numpy(rows)
