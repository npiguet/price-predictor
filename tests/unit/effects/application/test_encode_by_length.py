"""Encoding a batch's texts in length-sorted groups changes no output.

The groups exist for memory alone: padded to the batch's longest text, one
long chain made every line cost its width. Each text must still encode as it
does in one padded batch, in the batch's own row order, gradient included.
"""

from __future__ import annotations

import random

import pytest
import torch

from effects.application import text_staging
from effects.application.line_preparation import EncodedLine, collate_lines
from effects.application.mlm_masking import MaskedTokens
from effects.application.text_staging import encode_by_length
from effects.domain.ability_encoder import AbilityEncoder, AbilityEncoderConfig, EncoderInputs

_VOCAB = 40
_PAD = 0


def _lines(lengths: list[int], seed: int = 3) -> list[EncodedLine]:
    rng = random.Random(seed)
    return [
        EncodedLine(
            token_ids=[1] + [rng.randrange(2, _VOCAB) for _ in range(n - 1)],
            role_ids=[0] * n,
            numbers=[float(rng.randrange(3)) for _ in range(n)],
            number_mask=[rng.randrange(2) for _ in range(n)],
        )
        for n in lengths
    ]


@pytest.fixture
def encoder() -> AbilityEncoder:
    torch.manual_seed(0)
    model = AbilityEncoder(AbilityEncoderConfig(
        vocab_size=_VOCAB, e_dim=8, d_model=16, n_layers=2,
    ))
    return model.eval()


#: A budget of 24 padded positions groups ``_LENGTHS`` four ways.
@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(text_staging, "ENCODE_POSITIONS", 24)


# Shuffled lengths, so the groups reorder rows and the inverse has work to do.
_LENGTHS = [9, 2, 30, 5, 5, 17, 3, 12]


def test_vectors_match_one_padded_batch(encoder, small_chunks):
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    whole, _ = encoder(EncoderInputs(**inputs))
    grouped = encode_by_length(encoder, inputs, torch.device("cpu"))
    torch.testing.assert_close(grouped, whole, rtol=1e-5, atol=1e-5)


def test_gradient_matches_one_padded_batch(encoder, small_chunks):
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    weights = torch.randn(len(_LENGTHS), 8, generator=torch.Generator().manual_seed(1))

    whole, _ = encoder(EncoderInputs(**inputs))
    (whole * weights).sum().backward()
    expected = {n: p.grad.clone() for n, p in encoder.named_parameters() if p.grad is not None}
    encoder.zero_grad()

    grouped = encode_by_length(encoder, inputs, torch.device("cpu"))
    (grouped * weights).sum().backward()
    for name, grad in expected.items():
        # Summation order differs between the passes, so float32 noise scales
        # with the gradient's own size.
        torch.testing.assert_close(
            dict(encoder.named_parameters())[name].grad, grad,
            rtol=1e-4, atol=1e-5 * max(1.0, grad.abs().max().item()),
        )


def test_each_group_is_padded_to_its_own_longest(small_chunks):
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    chunks = text_staging._length_chunks(inputs["attention_mask"])
    assert [(rows.numel(), width) for rows, width in chunks] == [(4, 5), (2, 12), (1, 17), (1, 30)]
    assert sorted(torch.cat([rows for rows, _ in chunks]).tolist()) == list(range(8))


def test_a_group_holds_what_fits_the_budget_and_a_text_too_long_alone(small_chunks):
    """Within budget a group takes one more text; past it a text starts the
    next group, and a text alone longer than the budget is its own pass."""
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    for rows, width in text_staging._length_chunks(inputs["attention_mask"]):
        assert rows.numel() * width <= text_staging.ENCODE_POSITIONS or rows.numel() == 1


def test_short_texts_share_one_pass():
    """A step's many short texts are one pass, not one per 32 texts."""
    inputs = collate_lines(_lines([5, 7, 3, 6] * 100), _PAD)
    chunks = text_staging._length_chunks(inputs["attention_mask"])
    assert len(chunks) == 1
    assert chunks[0][0].numel() == 400


def _masked_copy(inputs: dict, seed: int = 5) -> dict:
    """``inputs`` with some real tokens replaced, as the MLM pass's copy."""
    copy = dict(inputs)
    picks = (torch.rand(inputs["token_ids"].shape, generator=torch.Generator().manual_seed(seed))
             < 0.3) & inputs["attention_mask"].bool()
    picks[:, 0] = False
    copy["token_ids"] = inputs["token_ids"].masked_fill(picks, _VOCAB - 1)
    return copy


def _mlm(copy: dict, positions: torch.Tensor) -> MaskedTokens:
    """``copy`` masked at ``positions``; the targets, which encoding never
    reads, are the copy's own ids there."""
    return MaskedTokens(copy, positions, copy["token_ids"].flatten()[positions])


def _positions(inputs: dict, share: float = 1.0, seed: int = 7) -> torch.Tensor:
    """Flat indices of a ``share`` of ``inputs``' real tokens, as the MLM
    pass's masked positions."""
    real = inputs["attention_mask"].bool()
    real &= torch.rand(real.shape, generator=torch.Generator().manual_seed(seed)) < share
    return real.flatten().nonzero().squeeze(1)


def test_a_copy_shares_the_passes_and_reads_as_two_passes_would(encoder, small_chunks):
    """The texts' vectors and the copy's token outputs at every real position,
    from shared passes, are each what a pass of their own gives."""
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    copy = _masked_copy(inputs)
    vectors, copy_tokens = text_staging.encode_with_copy(
        encoder, inputs, _mlm(copy, _positions(inputs)), torch.device("cpu"))
    whole, _ = encoder(EncoderInputs(**inputs))
    _, copy_whole = encoder(EncoderInputs(**copy))
    torch.testing.assert_close(vectors, whole, rtol=1e-5, atol=1e-5)
    real = inputs["attention_mask"].bool()
    torch.testing.assert_close(copy_tokens, copy_whole[real], rtol=1e-5, atol=1e-5)


def test_the_copy_s_outputs_come_back_at_the_positions_asked_for(encoder, small_chunks):
    """Some positions, in the order given, wherever their rows' groups fell."""
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    copy = _masked_copy(inputs)
    positions = _positions(inputs, share=0.3)
    shuffle = torch.randperm(positions.numel(), generator=torch.Generator().manual_seed(2))
    positions = positions[shuffle]
    _, copy_tokens = text_staging.encode_with_copy(
        encoder, inputs, _mlm(copy, positions), torch.device("cpu"))
    _, copy_whole = encoder(EncoderInputs(**copy))
    expected = copy_whole.reshape(-1, copy_whole.shape[-1]).index_select(0, positions)
    torch.testing.assert_close(copy_tokens, expected, rtol=1e-5, atol=1e-5)


def test_a_shared_pass_trains_as_the_two_passes_did(encoder, small_chunks):
    """One backward over both outputs is the sum of the two passes' gradients."""
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    copy = _masked_copy(inputs)
    weights = torch.randn(len(_LENGTHS), 8, generator=torch.Generator().manual_seed(1))
    real = inputs["attention_mask"].bool()

    def loss(vectors, tokens):
        return (vectors * weights).sum() + tokens.square().sum()

    whole, _ = encoder(EncoderInputs(**inputs))
    _, copy_whole = encoder(EncoderInputs(**copy))
    loss(whole, copy_whole[real]).backward()
    expected = {n: p.grad.clone() for n, p in encoder.named_parameters() if p.grad is not None}
    encoder.zero_grad()

    loss(*text_staging.encode_with_copy(
        encoder, inputs, _mlm(copy, _positions(inputs)), torch.device("cpu"))).backward()
    for name, grad in expected.items():
        # Summation order differs between the passes, so float32 noise scales
        # with the gradient's own size.
        torch.testing.assert_close(
            dict(encoder.named_parameters())[name].grad, grad,
            rtol=1e-4, atol=1e-5 * max(1.0, grad.abs().max().item()),
        )


def test_a_copy_of_the_first_rows_alone_reads_as_its_own_pass(encoder, small_chunks):
    """A split step's piece copies only the texts it scores, its first rows:
    every text's vector still comes back in row order, and the copy's outputs
    at its positions are what a pass over those rows alone gives."""
    inputs = collate_lines(_lines(_LENGTHS), _PAD)
    first = 5
    copy = {key: value[:first] for key, value in _masked_copy(inputs).items()}
    positions = _positions(copy, share=0.5)
    vectors, copy_tokens = text_staging.encode_with_copy(
        encoder, inputs, _mlm(copy, positions), torch.device("cpu"))
    whole, _ = encoder(EncoderInputs(**inputs))
    _, copy_whole = encoder(EncoderInputs(**copy))
    torch.testing.assert_close(vectors, whole, rtol=1e-5, atol=1e-5)
    expected = copy_whole.reshape(-1, copy_whole.shape[-1]).index_select(0, positions)
    torch.testing.assert_close(copy_tokens, expected, rtol=1e-5, atol=1e-5)
