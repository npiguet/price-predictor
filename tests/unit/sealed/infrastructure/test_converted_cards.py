"""Unit tests for ConvertedCards: a converted card's text, parsed card and
embedding by card name."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from price_predictor.infrastructure.card_filenames import sanitize_card_name
from sealed.domain.deck import BASIC_LAND_NAMES
from sealed.infrastructure.card_files import ConvertedCards


def _write_npz(letter_dir: Path, name: str, emb: np.ndarray) -> Path:
    letter_dir.mkdir(parents=True, exist_ok=True)
    path = letter_dir / f"{name}.npz"
    np.savez_compressed(path, embedding=emb)
    return path


class TestSanitizeCardName:
    def test_lowercases_and_underscores(self):
        assert sanitize_card_name("Lightning Bolt") == "lightning_bolt"

    def test_strips_apostrophes(self):
        assert sanitize_card_name("Urza's Saga") == "urzas_saga"

    def test_strips_accents(self):
        assert sanitize_card_name("Dand\u00e2n") == "dandan"

    def test_double_slash_becomes_underscore(self):
        assert sanitize_card_name("Glassworks // Shattered Yard") == "glassworks_shattered_yard"

    def test_strips_punctuation(self):
        assert sanitize_card_name("Borborygmos, Enraged!") == "borborygmos_enraged"

    def test_collapses_underscore_runs(self):
        # "&" is stripped but leaves the surrounding spaces -> "__" -> "_".
        assert sanitize_card_name("Anchovy & Banana Pizza") == "anchovy_banana_pizza"
        assert sanitize_card_name("Don & Leo, Problem Solvers") == "don_leo_problem_solvers"


def _write_txt(letter_dir: Path, name: str, text: str) -> None:
    letter_dir.mkdir(parents=True, exist_ok=True)
    (letter_dir / f"{name}.txt").write_text(text, encoding="utf-8")


class TestEmbedding:
    def test_exact_match(self, tmp_path):
        emb = np.arange(8, dtype=np.float32)
        _write_npz(tmp_path / "l", "lightning_bolt", emb)
        loc = ConvertedCards(tmp_path)
        np.testing.assert_array_equal(loc.embedding("Lightning Bolt"), emb)

    def test_returns_none_when_missing(self, tmp_path):
        loc = ConvertedCards(tmp_path)
        assert loc.embedding("Nonexistent Card") is None

    def test_double_faced_resolved_by_prefix(self, tmp_path):
        emb = np.random.randn(8).astype(np.float32)
        _write_npz(tmp_path / "m", "mosswood_dreadknight_dread_whispers", emb)
        loc = ConvertedCards(tmp_path)
        np.testing.assert_array_equal(loc.embedding("Mosswood Dreadknight"), emb)

    def test_accented_name_resolved(self, tmp_path):
        emb = np.random.randn(8).astype(np.float32)
        _write_npz(tmp_path / "d", "dandan", emb)
        loc = ConvertedCards(tmp_path)
        assert loc.embedding("Dand\u00e2n") is not None

    def test_exact_match_preferred_over_prefix(self, tmp_path):
        emb1 = np.random.randn(8).astype(np.float32)
        emb2 = np.random.randn(8).astype(np.float32)
        d_dir = tmp_path / "f"
        _write_npz(d_dir, "fire", emb1)
        _write_npz(d_dir, "fire_ice", emb2)
        loc = ConvertedCards(tmp_path)
        np.testing.assert_array_equal(loc.embedding("Fire"), emb1)

    def test_a_returned_embedding_is_the_callers_own_copy(self, tmp_path):
        emb = np.arange(4, dtype=np.float32)
        _write_npz(tmp_path / "l", "lightning_bolt", emb)
        loc = ConvertedCards(tmp_path)
        loc.embedding("Lightning Bolt")[:] = 99.0
        np.testing.assert_array_equal(loc.embedding("Lightning Bolt"), emb)


class TestText:
    def test_text_file_lookup(self, tmp_path):
        _write_txt(tmp_path / "l", "lightning_bolt", "name:Lightning Bolt\n")
        loc = ConvertedCards(tmp_path)
        assert loc.text("Lightning Bolt").text.startswith("name:")
        assert "Lightning Bolt" in loc
        assert loc.stem("Lightning Bolt") == "lightning_bolt"

    def test_missing_text_returns_none(self, tmp_path):
        loc = ConvertedCards(tmp_path)
        assert loc.text("Nonexistent") is None
        assert "Nonexistent" not in loc
        assert loc.stem("Nonexistent") is None
        assert loc.card("Nonexistent") is None

    def test_the_parsed_card(self, tmp_path):
        _write_txt(tmp_path / "l", "lightning_bolt",
                   "name: lightning bolt\nmana cost: {R}\ntypes: instant\n")
        card = ConvertedCards(tmp_path).card("Lightning Bolt")
        assert card.name == "lightning bolt"

    def test_a_card_whose_text_does_not_parse_is_none(self, tmp_path):
        _write_txt(tmp_path / "x", "xbroken", "name: xbroken\n")
        loc = ConvertedCards(tmp_path)
        assert "Xbroken" in loc
        assert loc.card("Xbroken") is None


class TestRebalancedAndFaceFallback:
    def test_alchemy_rebalanced_resolved_in_rebalanced_dir(self, tmp_path):
        # "A-Akki Ronin" -> cardsfolder/rebalanced/a-akki_ronin.txt
        _write_txt(tmp_path / "rebalanced", "a-akki_ronin", "name:Akki Ronin\n")
        _write_txt(tmp_path / "a", "a_akki_ronin", "name:elsewhere\n")
        loc = ConvertedCards(tmp_path)
        assert loc.stem("A-Akki Ronin") == "a-akki_ronin"
        assert loc.text("A-Akki Ronin").text == "name:Akki Ronin\n"

    def test_meld_combined_name_falls_back_to_front_face(self, tmp_path):
        # Forge stores meld cards under the front-face name only.
        _write_txt(tmp_path / "b", "bruna_the_fading_light", "name:Bruna\n")
        loc = ConvertedCards(tmp_path)
        assert loc.stem(
            "Bruna, the Fading Light // Brisela, Voice of Nightmares",
        ) == "bruna_the_fading_light"

    def test_typo_in_dfc_filename_resolved_via_front_face_prefix(self, tmp_path):
        # Forge filename has a typo ("...minsdstinger"); the front-face
        # prefix search still finds it.
        _write_txt(tmp_path / "a", "aetherblade_agent_gitaxian_minsdstinger", "x")
        loc = ConvertedCards(tmp_path)
        assert loc.stem("Aetherblade Agent // Gitaxian Mindstinger") == (
            "aetherblade_agent_gitaxian_minsdstinger"
        )

    def test_amp_card_collapsed_underscores(self, tmp_path):
        _write_txt(tmp_path / "a", "anchovy_banana_pizza", "x")
        assert "Anchovy & Banana Pizza" in ConvertedCards(tmp_path)

    def test_a_card_is_not_found_outside_its_letter_directory(self, tmp_path):
        _write_txt(tmp_path, "ajanis_pridemate", "name: Ajani's Pridemate\n")
        assert "Ajani's Pridemate" not in ConvertedCards(tmp_path)


class TestEmbeddingsApartFromTheCards:
    """``card_embeddings_path``: the ``.npz`` tree laid out like the cards, elsewhere."""

    def _trees(self, tmp_path):
        cards, embeddings = tmp_path / "converted" / "cardsfolder", tmp_path / "cache"
        _write_txt(cards / "l", "lightning_bolt", "name: lightning bolt\n")
        return cards, embeddings

    def test_the_embedding_is_read_from_the_embeddings_tree(self, tmp_path):
        cards, embeddings = self._trees(tmp_path)
        emb = np.arange(4, dtype=np.float32)
        _write_npz(embeddings / "l", "lightning_bolt", emb)
        loc = ConvertedCards(cards, card_embeddings_path=embeddings)
        np.testing.assert_array_equal(loc.embedding("Lightning Bolt"), emb)
        assert loc.text("Lightning Bolt").text == "name: lightning bolt\n"
        assert loc.embeddings_dir == embeddings
        assert loc.cards_dir == cards

    def test_an_embedding_beside_the_cards_is_not_read(self, tmp_path):
        cards, embeddings = self._trees(tmp_path)
        _write_npz(cards / "l", "lightning_bolt", np.zeros(4, dtype=np.float32))
        loc = ConvertedCards(cards, card_embeddings_path=embeddings)
        assert loc.embedding("Lightning Bolt") is None

    def test_a_prefix_hit_is_checked_against_the_cards_own_name_line(self, tmp_path):
        """``Undercity`` must not resolve to ``undercity_dire_rat.npz``: the
        name line read is the card's, in the cards tree."""
        cards, embeddings = self._trees(tmp_path)
        _write_txt(cards / "u", "undercity_dire_rat", "name: undercity dire rat\n")
        _write_txt(cards / "f", "fire_ice", "name: fire\n")
        _write_npz(embeddings / "u", "undercity_dire_rat", np.zeros(4, dtype=np.float32))
        fire = np.ones(4, dtype=np.float32)
        _write_npz(embeddings / "f", "fire_ice", fire)
        loc = ConvertedCards(cards, card_embeddings_path=embeddings)
        assert loc.embedding("Undercity") is None
        np.testing.assert_array_equal(loc.embedding("Fire"), fire)

    def test_the_expected_embedding_path_is_in_the_embeddings_tree(self, tmp_path):
        cards, embeddings = self._trees(tmp_path)
        loc = ConvertedCards(cards, card_embeddings_path=embeddings)
        assert loc.expected_embedding_path("Lightning Bolt") == (
            embeddings / "l" / "lightning_bolt.npz"
        )

    def test_without_one_the_embeddings_are_the_cards_own_tree(self, tmp_path):
        cards, _ = self._trees(tmp_path)
        emb = np.arange(4, dtype=np.float32)
        _write_npz(cards / "l", "lightning_bolt", emb)
        loc = ConvertedCards(cards)
        assert loc.embeddings_dir == cards
        np.testing.assert_array_equal(loc.embedding("Lightning Bolt"), emb)
        assert loc.expected_embedding_path("Lightning Bolt") == cards / "l" / "lightning_bolt.npz"


class TestEmbeddingWidth:
    def test_the_width_of_the_first_stored_embedding(self, tmp_path):
        _write_npz(tmp_path / "cache" / "a", "c", np.zeros(6, dtype=np.float32))
        loc = ConvertedCards(tmp_path / "cards", card_embeddings_path=tmp_path / "cache")
        assert loc.embedding_width() == 6

    def test_a_file_that_is_no_embedding_is_passed_over(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "a" / "broken.npz").write_bytes(b"not an archive")
        _write_npz(tmp_path / "b", "c", np.zeros(3, dtype=np.float32))
        assert ConvertedCards(tmp_path).embedding_width() == 3

    def test_none_without_a_stored_embedding(self, tmp_path):
        assert ConvertedCards(tmp_path).embedding_width() is None


class TestBasicLandConstants:
    def test_lowercase_set_contents(self):
        """Every Basic-supertype card, as Forge's rule in ``BasicLands.java`` has it."""
        assert BASIC_LAND_NAMES == {
            "plains", "island", "swamp", "mountain", "forest", "wastes",
            "snow-covered plains", "snow-covered island", "snow-covered swamp",
            "snow-covered mountain", "snow-covered forest", "snow-covered wastes",
        }
