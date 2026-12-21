"""Unit tests for ``CardEmbeddingTable``: each distinct card's embedding read
once and kept as one row of a matrix."""

from __future__ import annotations

import numpy as np

from sealed.infrastructure.card_files import CardEmbeddingTable, ConvertedCards


class _Cards:
    """Three-wide embeddings by card name, counting every read; a name holding
    ``absent`` has none."""

    def __init__(self) -> None:
        self.reads: list[str] = []

    def embedding(self, name: str) -> np.ndarray | None:
        self.reads.append(name)
        if "absent" in name:
            return None
        return np.full(3, float(len(name)), dtype=np.float64)


def _written_cards(tmp_path, names: list[str]) -> ConvertedCards:
    """A converted-cards tree holding a text and an embedding for each name."""
    for position, name in enumerate(names):
        letter = tmp_path / name[0]
        letter.mkdir(exist_ok=True)
        (letter / f"{name}.txt").write_text(f"name: {name}\n", encoding="utf-8")
        np.savez_compressed(
            letter / f"{name}.npz", embedding=np.full(4, position, dtype=np.float32),
        )
    return ConvertedCards(tmp_path)


class TestRows:
    def test_a_card_gets_the_next_row_the_first_time_it_is_asked_for(self):
        table = CardEmbeddingTable(_Cards())

        assert [table.row("bb"), table.row("a"), table.row("bb"), table.row("ccc")] == [0, 1, 0, 2]
        assert table.names == ("bb", "a", "ccc")

    def test_an_embedding_is_read_once_per_card(self):
        cards = _Cards()
        table = CardEmbeddingTable(cards)

        for name in ("a", "bb", "a", "absent", "bb", "absent"):
            table.row(name)

        assert cards.reads == ["a", "bb", "absent"]

    def test_a_card_without_an_embedding_has_no_row_and_is_listed_as_missing(self):
        table = CardEmbeddingTable(_Cards())

        rows = [table.row(name) for name in ("a", "absent 2", "bb", "absent 1", "absent 2")]

        assert rows == [0, None, 1, None, None]
        assert table.missing == ("absent 2", "absent 1")
        assert table.names == ("a", "bb")

    def test_it_reads_the_embeddings_of_a_converted_cards_tree(self, tmp_path):
        table = CardEmbeddingTable(_written_cards(tmp_path, ["bolt", "ajani"]))

        assert [table.row("ajani"), table.row("bolt"), table.row("No Such Card")] == [0, 1, None]
        assert table.matrix().tolist() == [[1.0] * 4, [0.0] * 4]


class TestMatrix:
    def test_the_matrix_holds_one_float32_row_per_card_in_row_order(self):
        table = CardEmbeddingTable(_Cards())
        table.row("bb")
        table.row("absent")
        table.row("a")

        matrix = table.matrix()

        assert matrix.dtype == np.float32
        assert matrix.tolist() == [[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]
        assert table.width == 3

    def test_before_any_embedding_is_read_the_matrix_has_no_rows_and_no_width_is_known(self):
        table = CardEmbeddingTable(_Cards())
        table.row("absent")

        assert table.matrix().shape == (0, 1)
        assert table.matrix().dtype == np.float32
        assert table.width is None


class TestLoad:
    def test_loaded_cards_get_their_rows_in_the_order_given(self, tmp_path):
        names = [f"card{position:02d}" for position in range(40)]
        table = CardEmbeddingTable(_written_cards(tmp_path, names))

        table.load([*reversed(names), "No Such Card", names[3]])

        assert table.names == tuple(reversed(names))
        assert table.missing == ("No Such Card",)
        assert table.matrix()[:, 0].tolist() == [float(p) for p in reversed(range(40))]

    def test_a_card_already_in_the_table_keeps_its_row_and_is_not_read_again(self):
        cards = _Cards()
        table = CardEmbeddingTable(cards)
        table.row("bb")

        table.load(["a", "bb", "ccc"])

        assert table.names == ("bb", "a", "ccc")
        assert sorted(cards.reads) == ["a", "bb", "ccc"]


class TestClear:
    def test_a_cleared_table_starts_again_at_row_zero_and_reads_again(self):
        cards = _Cards()
        table = CardEmbeddingTable(cards)
        table.row("a")
        table.row("absent")

        table.clear()

        assert table.names == ()
        assert table.missing == ()
        assert table.row("bb") == 0
        assert table.row("a") == 1
        assert cards.reads == ["a", "absent", "bb", "a"]

    def test_a_cleared_table_keeps_the_width_it_learnt(self):
        table = CardEmbeddingTable(_Cards())
        table.row("a")

        table.clear()

        assert table.width == 3
        assert table.matrix().shape == (0, 3)
