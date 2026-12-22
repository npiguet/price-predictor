"""``scorer_training_examples``: match outcomes built into training examples over one
embedding table, and batched by ``example_loader``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sealed.domain.card_embedding_layout import total_dim
from sealed.domain.deck import Deck
from sealed.domain.match import MatchOutcome
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.scorer_training_examples import (
    EmbeddingTable,
    build_training_examples,
    example_loader,
)

D_MODEL = total_dim(256)

SAMPLE_LINE = (
    "2026-04-22T14:30:05Z;run-xyz;RVR;forge-best;gen-2;"
    "CardA|CardB;CardC|CardD;"
    "ABA;BAB;47"
)


def _outcome(deck_a: list[str], deck_b: list[str], games: str) -> MatchOutcome:
    """Build a MatchOutcome fixture; every game is played first by A."""
    return MatchOutcome(
        timestamp="2026-04-22T14:30:05Z",
        run_id="run-xyz",
        set_code="RVR",
        method_a="forge-best",
        method_b="forge-3sub",
        deck_a=Deck.of(deck_a),
        deck_b=Deck.of(deck_b),
        games=games,
        play="A" * len(games),
        duration_s=47,
    )


def _make_embeddings(tmp_path, cards: dict[str, np.ndarray]) -> Path:
    """Create .npz embedding files for test cards (in first-letter subdirs)."""
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    for name, emb in cards.items():
        letter_dir = cards_dir / name[0]
        letter_dir.mkdir(exist_ok=True)
        np.savez_compressed(letter_dir / f"{name}.npz", embedding=emb)
    return cards_dir


class TestBuildMatchTrainingExamples:
    def test_builds_winner_loser_index_tensors(self, tmp_path):
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {
            "card_a": emb,
            "card_b": emb + 1,
        })
        outcomes = [_outcome(["card_a"], ["card_b"], "AA")]
        examples, table = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 1
        assert examples[0].winner_indices.shape == (1,)
        assert examples[0].loser_indices.shape == (1,)
        assert table.num_cards == 2

    def test_margin_populated_from_games_string(self, tmp_path):
        """A 4-0 sweep yields margin=4; a 4-3 squeaker yields margin=1."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {
            "card_a": emb,
            "card_b": emb + 1,
        })
        outcomes = [
            _outcome(["card_a"], ["card_b"], "AAAA"),         # 4-0 sweep
            _outcome(["card_a"], ["card_b"], "ABABABA"),      # 4-3 squeaker
            _outcome(["card_a"], ["card_b"], "BABBAB"),       # 2-4, margin=2
        ]
        examples, _ = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert [ex.margin for ex in examples] == [4, 1, 2]

    def test_filters_basic_lands(self, tmp_path):
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {"card_a": emb})
        outcomes = [_outcome(
            ["card_a", "Mountain", "Mountain"],
            ["card_a"],
            "AA",
        )]
        examples, _ = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert examples[0].winner_indices.shape[0] == 1

    def test_double_slash_card_name_resolved(self, tmp_path):
        """Glassworks // Shattered Yard resolves to glassworks_shattered_yard.npz."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {
            "glassworks_shattered_yard": emb,
        })
        outcomes = [_outcome(
            ["Glassworks // Shattered Yard"],
            ["Glassworks // Shattered Yard"],
            "AA",
        )]
        examples, _ = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 1

    def test_accented_card_name_resolved(self, tmp_path):
        """Dandân (with accent) resolves to dandan.npz on disk."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {"dandan": emb})
        outcomes = [_outcome(
            ["Dandân"],
            ["Dandân"],
            "AA",
        )]
        examples, _ = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 1

    def test_double_faced_card_found_by_prefix(self, tmp_path):
        """A DFC stored as 'frontface_backface.npz' is found by front-face name."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {"mosswood_dreadknight_dread_whispers": emb})
        outcomes = [_outcome(
            ["Mosswood Dreadknight"],
            ["Mosswood Dreadknight"],
            "AA",
        )]
        examples, table = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 1
        idx = examples[0].winner_indices[0].item()
        np.testing.assert_array_equal(table.embedding.weight[idx].numpy(), emb)

    def test_missing_card_skips_match(self, tmp_path):
        cards_dir = tmp_path / "cards"
        cards_dir.mkdir()
        outcomes = [_outcome(["nonexistent"], ["also_missing"], "AA")]
        examples, _ = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 0

    def test_shared_table_across_examples(self, tmp_path):
        """Two matches reusing the same card share one table row."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {
            "card_a": emb,
            "card_b": emb + 1,
        })
        outcomes = [
            _outcome(["card_a"], ["card_b"], "AA"),
            _outcome(["card_a"], ["card_b"], "ABA"),
        ]
        examples, table = build_training_examples(outcomes, ConvertedCards(cards_dir))
        assert len(examples) == 2
        assert table.num_cards == 2
        assert examples[0].winner_indices.tolist() == examples[1].winner_indices.tolist()


class TestEmbeddingTable:
    def test_lookup_returns_seeded_vectors(self):
        vecs = torch.randn(3, D_MODEL)
        table = EmbeddingTable(vecs, ["a", "b", "c"])
        out = table(torch.tensor([0, 2]))
        torch.testing.assert_close(out[0], vecs[0])
        torch.testing.assert_close(out[1], vecs[2])

    def test_names_holds_each_row_s_card_in_row_order(self, tmp_path):
        """Rows are numbered in sorted name order, whatever order decks name them in."""
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = _make_embeddings(tmp_path, {"card_b": emb, "card_a": emb + 1, "card_c": emb})
        outcomes = [_outcome(["card_c", "card_a"], ["card_b"], "AA")]

        examples, table = build_training_examples(outcomes, ConvertedCards(cards_dir))

        assert table.names == ("card_a", "card_b", "card_c")
        assert [table.names[row] for row in examples[0].winner_indices.tolist()] == [
            "card_c", "card_a"]


class TestFeatureStats:
    """``feature_stats`` is the mean and std of the deterministic features
    over every card of the examples' decks."""

    def _table(self, tmp_path, features: dict[str, float]):
        """A table of cards whose last deterministic feature is the given
        value and whose other features are 2, and one example per pair."""
        cards = {}
        for name, value in features.items():
            emb = np.full(D_MODEL, 2.0, dtype=np.float32)
            emb[-1] = value
            cards[name] = emb
        names = sorted(features)
        outcomes = [_outcome([a], [b], "AA") for a, b in zip(names, names[1:], strict=False)]
        return build_training_examples(outcomes, ConvertedCards(_make_embeddings(tmp_path, cards)))

    def test_a_card_counts_once_per_deck_holding_it(self, tmp_path):
        examples, table = self._table(tmp_path, {"card_a": 0.0, "card_b": 3.0, "card_c": 6.0})

        mean, std = table.feature_stats(examples)

        # card_a, card_b | card_b, card_c: the middle card is in two decks.
        played = torch.tensor([0.0, 3.0, 3.0, 6.0])
        assert mean.shape == (32,)
        assert mean[-1].item() == pytest.approx(played.mean().item())
        assert std[-1].item() == pytest.approx(played.std().item())

    def test_a_feature_that_never_varies_has_a_std_of_one(self, tmp_path):
        examples, table = self._table(tmp_path, {"card_a": 0.0, "card_b": 3.0})

        mean, std = table.feature_stats(examples)

        assert mean[0].item() == 2.0
        assert std[0].item() == 1.0

    def test_only_the_given_examples_count(self, tmp_path):
        examples, table = self._table(tmp_path, {"card_a": 0.0, "card_b": 3.0, "card_c": 6.0})

        mean, _ = table.feature_stats(examples[:1])

        assert mean[-1].item() == pytest.approx(1.5)


class TestSetTextVectors:
    """``set_pooled_vectors`` splices pooled card vectors into the leading
    ``2 * encoder_d_model`` columns while leaving the trailing
    deterministic-feature slice untouched, and gradients flow back through
    the source tensor (FR-007)."""

    def _table(self):
        encoder_d_model = 8
        pooled_vector_dim = 2 * encoder_d_model
        d_model = pooled_vector_dim + 32  # FEATURE_COUNT
        baseline = torch.randn(4, d_model)
        return baseline, EmbeddingTable(baseline, ["a", "b", "c", "d"])

    _POOLED_VECTOR_DIM = 16  # 2 * encoder_d_model
    _INDICES = (1, 3)

    def _splice_zeros(self):
        """The baseline rows and the table's rows 1 and 3 after zero pooled
        vectors are spliced into them."""
        baseline, table = self._table()
        indices = torch.tensor(self._INDICES, dtype=torch.long)
        table.set_pooled_vectors(indices, torch.zeros(2, self._POOLED_VECTOR_DIM))
        return baseline[indices], table(indices)

    def test_text_columns_overwritten(self):
        _, out = self._splice_zeros()
        torch.testing.assert_close(
            out[:, :self._POOLED_VECTOR_DIM], torch.zeros(2, self._POOLED_VECTOR_DIM),
        )

    def test_deterministic_slice_untouched(self):
        baseline_rows, out = self._splice_zeros()
        torch.testing.assert_close(
            out[:, self._POOLED_VECTOR_DIM:], baseline_rows[:, self._POOLED_VECTOR_DIM:],
        )

    def test_gradient_flows_back_through_pooled_vectors(self):
        baseline, table = self._table()
        encoder_d_model = 8
        pooled_vector_dim = 2 * encoder_d_model
        indices = torch.tensor([1, 3], dtype=torch.long)
        # ``pooled_vectors`` is a derived tensor with grad-tracked source so we
        # can check that the source's grad gets populated through the splice.
        source = torch.randn(2, pooled_vector_dim, requires_grad=True)
        pooled_vectors = source * 2.0

        table.set_pooled_vectors(indices, pooled_vectors)
        out = table(indices)
        loss = out[:, :pooled_vector_dim].sum()
        loss.backward()

        assert source.grad is not None
        assert source.grad.shape == source.shape
        assert source.grad.abs().sum().item() > 0


def _one_batch(tmp_path, *decks: tuple[int, int, int]):
    """The single batch ``example_loader`` makes of one example per
    ``(winner cards, loser cards, margin)``, in order."""
    emb = np.random.randn(D_MODEL).astype(np.float32)
    cards = ConvertedCards(_make_embeddings(tmp_path, {"card_a": emb}))
    outcomes = [
        _outcome(["card_a"] * winners, ["card_a"] * losers, "A" * margin)
        for winners, losers, margin in decks
    ]
    examples, _ = build_training_examples(outcomes, cards)
    (batch,) = example_loader(examples, batch_size=len(examples), shuffle=False)
    return batch


class TestExampleLoaderBatches:
    def test_variable_length_padding(self, tmp_path):
        """Collate should pad to max length with boolean masks."""
        batch = _one_batch(tmp_path, (5, 3, 1), (8, 6, 1))
        assert batch.winner_indices.shape == (2, 8)
        assert batch.loser_indices.shape == (2, 6)
        assert batch.winner_mask.shape == (2, 8)
        assert batch.loser_mask.shape == (2, 6)

    def test_mask_marks_real_cards_true(self, tmp_path):
        batch = _one_batch(tmp_path, (3, 2, 1), (5, 4, 1))
        assert batch.winner_mask[0, :3].all()
        assert not batch.winner_mask[0, 3:].any()
        assert batch.winner_mask[1, :5].all()

    def test_collate_propagates_margin(self, tmp_path):
        """Per-example margin lands in batch.margins as float tensor."""
        batch = _one_batch(tmp_path, (3, 2, 1), (4, 3, 4))
        assert batch.margins.dtype == torch.float
        assert batch.margins.shape == (2,)
        assert batch.margins.tolist() == [1.0, 4.0]

    def test_to_gives_the_same_batch_on_the_device(self, tmp_path):
        batch = _one_batch(tmp_path, (3, 2, 1), (4, 3, 4))

        moved = batch.to(torch.device("cpu"))

        assert moved.winner_indices.device == torch.device("cpu")
        for field in ("winner_indices", "loser_indices", "winner_mask", "loser_mask", "margins"):
            assert torch.equal(getattr(moved, field), getattr(batch, field)), field
