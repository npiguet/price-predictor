"""``scorer_examples``: match outcomes built into training examples over one
embedding table, and batched by ``example_loader``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sealed.domain.card_embedding_layout import total_dim
from sealed.domain.deck import Deck
from sealed.domain.match import MatchOutcome
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.scorer_examples import (
    EmbeddingTable,
    MatchTrainingExample,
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


class TestBuildMatchTrainingExamples:
    def _make_embeddings(self, tmp_path, cards: dict[str, np.ndarray]) -> Path:
        """Create .npz embedding files for test cards (in first-letter subdirs)."""
        cards_dir = tmp_path / "cards"
        cards_dir.mkdir()
        for name, emb in cards.items():
            letter_dir = cards_dir / name[0]
            letter_dir.mkdir(exist_ok=True)
            np.savez_compressed(letter_dir / f"{name}.npz", embedding=emb)
        return cards_dir

    def test_builds_winner_loser_index_tensors(self, tmp_path):
        emb = np.random.randn(D_MODEL).astype(np.float32)
        cards_dir = self._make_embeddings(tmp_path, {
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
        cards_dir = self._make_embeddings(tmp_path, {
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
        cards_dir = self._make_embeddings(tmp_path, {"card_a": emb})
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
        cards_dir = self._make_embeddings(tmp_path, {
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
        cards_dir = self._make_embeddings(tmp_path, {"dandan": emb})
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
        cards_dir = self._make_embeddings(tmp_path, {"mosswood_dreadknight_dread_whispers": emb})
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
        cards_dir = self._make_embeddings(tmp_path, {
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
        table = EmbeddingTable(vecs, {"a": 0, "b": 1, "c": 2})
        out = table(torch.tensor([0, 2]))
        torch.testing.assert_close(out[0], vecs[0])
        torch.testing.assert_close(out[1], vecs[2])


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
        return baseline, EmbeddingTable(baseline, {"a": 0, "b": 1, "c": 2, "d": 3})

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


def _example(winners: int, losers: int, margin: int = 1) -> MatchTrainingExample:
    """A training example whose decks hold ``winners`` and ``losers`` cards."""
    return MatchTrainingExample(
        winner_indices=torch.arange(winners, dtype=torch.long),
        loser_indices=torch.arange(losers, dtype=torch.long),
        margin=margin,
    )


def _one_batch(examples):
    """The single batch ``example_loader`` makes of ``examples``, in order."""
    (batch,) = example_loader(examples, batch_size=len(examples), shuffle=False)
    return batch


class TestExampleLoaderBatches:
    def test_variable_length_padding(self):
        """Collate should pad to max length with boolean masks."""
        batch = _one_batch([_example(5, 3), _example(8, 6)])
        assert batch.winner_indices.shape == (2, 8)
        assert batch.loser_indices.shape == (2, 6)
        assert batch.winner_mask.shape == (2, 8)
        assert batch.loser_mask.shape == (2, 6)

    def test_mask_marks_real_cards_true(self):
        batch = _one_batch([_example(3, 2), _example(5, 4)])
        assert batch.winner_mask[0, :3].all()
        assert not batch.winner_mask[0, 3:].any()
        assert batch.winner_mask[1, :5].all()

    def test_collate_propagates_margin(self):
        """Per-example margin lands in batch.margins as float tensor."""
        batch = _one_batch([_example(3, 2, margin=1), _example(4, 3, margin=4)])
        assert batch.margins.dtype == torch.float
        assert batch.margins.shape == (2,)
        assert batch.margins.tolist() == [1.0, 4.0]
