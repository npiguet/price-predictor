"""A card embedding written through an embedding slot of ``ConvertedCards``:
an ``.npz`` file under the key ``embedding`` at the card's place in the
embeddings tree, written atomically."""

from __future__ import annotations

import os

import numpy as np

from sealed.infrastructure.card_files import ConvertedCards


def _cards(tmp_path, *, apart: bool = False) -> ConvertedCards:
    """One converted card, ``c/card.txt``, its embeddings beside it or apart."""
    cards = tmp_path / "cardsfolder"
    (cards / "c").mkdir(parents=True)
    (cards / "c" / "card.txt").write_text("name: card\n", encoding="utf-8")
    return ConvertedCards(cards, card_embeddings_path=tmp_path / "cache" if apart else None)


def _only_slot(cards: ConvertedCards):
    (slot,) = cards.embedding_slots()
    return slot


class TestEmbeddingSlots:
    def test_a_slot_names_its_card_and_reads_its_text(self, tmp_path):
        slot = _only_slot(_cards(tmp_path))
        assert slot.label == str(tmp_path / "cardsfolder" / "c" / "card.txt")
        assert slot.text().text == "name: card\n"
        assert not slot.encoded

    def test_the_slots_come_in_sorted_file_order(self, tmp_path):
        cards = _cards(tmp_path)
        (tmp_path / "cardsfolder" / "a").mkdir()
        (tmp_path / "cardsfolder" / "a" / "other.txt").write_text("x", encoding="utf-8")
        labels = [slot.label for slot in cards.embedding_slots()]
        assert labels == sorted(labels)
        assert len(labels) == 2

    def test_save_fills_the_slot_beside_the_card(self, tmp_path):
        cards = _cards(tmp_path)
        _only_slot(cards).save(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        path = tmp_path / "cardsfolder" / "c" / "card.npz"
        np.testing.assert_array_almost_equal(np.load(path)["embedding"], [1.0, 2.0, 3.0])
        assert _only_slot(cards).encoded

    def test_save_leaves_no_temp_file(self, tmp_path):
        _only_slot(_cards(tmp_path)).save(np.array([1.0], dtype=np.float32))
        assert not (tmp_path / "cardsfolder" / "c" / "card.tmp.npz").exists()

    def test_save_creates_the_embeddings_tree_apart(self, tmp_path):
        cards = _cards(tmp_path, apart=True)
        _only_slot(cards).save(np.array([1.0, 2.0], dtype=np.float32))
        assert (tmp_path / "cache" / "c" / "card.npz").exists()
        assert not (tmp_path / "cardsfolder" / "c" / "card.npz").exists()
        np.testing.assert_array_almost_equal(cards.embedding("card"), [1.0, 2.0])

    def test_save_overwrites_an_existing_embedding(self, tmp_path):
        cards = _cards(tmp_path)
        _only_slot(cards).save(np.array([1.0], dtype=np.float32))
        _only_slot(cards).save(np.array([99.0], dtype=np.float32))
        np.testing.assert_array_almost_equal(cards.embedding("card"), [99.0])

    def test_clear_embeddings_empties_the_embeddings_tree_only(self, tmp_path):
        cards = _cards(tmp_path, apart=True)
        _only_slot(cards).save(np.array([1.0], dtype=np.float32))
        cards.clear_embeddings()
        assert not _only_slot(cards).encoded
        assert (tmp_path / "cardsfolder" / "c" / "card.txt").exists()


class TestSaveAtomicity:
    def test_atomic_write_uses_temp_then_rename(self, tmp_path, monkeypatch):
        """The temp file pattern: save writes {stem}.tmp.npz then os.replace."""
        replaced_pairs = []
        original_replace = os.replace

        def mock_replace(src, dst):
            replaced_pairs.append((src, dst))
            original_replace(src, dst)

        monkeypatch.setattr(os, "replace", mock_replace)

        _only_slot(_cards(tmp_path)).save(np.array([1.0], dtype=np.float32))

        assert len(replaced_pairs) == 1
        src, dst = replaced_pairs[0]
        assert src.endswith("card.tmp.npz")
        assert dst == str(tmp_path / "cardsfolder" / "c" / "card.npz")
