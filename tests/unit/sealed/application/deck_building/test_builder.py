"""``Builder``: a deck of a pool by deck search or by a picker's pick walk."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from sealed.application.deck_building import Builder
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_search import DeckSearch, DeckSearchSettings
from sealed.infrastructure.card_files import ConvertedCards
from tests.unit.sealed.application.deck_building.card_trees import WIDTH, card_tree, pool_of
from tests.unit.sealed.checkpoint_files import save_picker_checkpoint, tiny_scorer

#: The search has its own tests: here it only has to end.
_SHORT_SEARCH = DeckSearchSettings(max_iterations=2)


def _picker_file(path: Path, width: int = WIDTH) -> Path:
    torch.manual_seed(0)
    save_picker_checkpoint(
        path, DeckPicker(DeckPickerConfig(embedding_dim=width, n_layers=1, n_heads=2)))
    return path


@pytest.fixture(params=["searching", "picking"])
def builder_over(request, tmp_path):
    """Makes a builder of either kind over a tree of cards."""
    def make(cards) -> Builder:
        if request.param == "searching":
            return Builder.searching(tiny_scorer().eval(), cards, _SHORT_SEARCH)
        return Builder.picking(_picker_file(tmp_path / "picker.pt"), cards)

    return make


def test_a_deck_is_23_picked_cards_then_the_basics_of_their_colors(builder_over, tmp_path):
    pool = pool_of("a")
    deck = builder_over(card_tree(tmp_path / "cards", pool)).build(pool)

    assert deck is not None
    assert len(set(deck[:23])) == 23 and set(deck[:23]) <= set(pool)
    assert deck[23:] == ["Forest"] * 17


def test_a_pool_short_of_23_embeddable_cards_is_not_built(builder_over, tmp_path):
    pool = pool_of("a", 22)
    builder = builder_over(card_tree(tmp_path / "cards", pool))

    assert not builder.can_build([*pool, "unknown"])
    assert builder.build([*pool, "unknown"]) is None
    assert builder.can_build([*pool, pool[0]]), "a second copy counts"


def test_every_pool_of_a_batch_gets_the_deck_it_gets_alone(builder_over, tmp_path):
    """Pools of unequal length, one of them too small: the others are not shifted."""
    pools = [pool_of("a", 45), pool_of("b", 28), pool_of("c", 5), pool_of("d", 60)]
    builder = builder_over(card_tree(tmp_path / "cards", sum(pools, [])))

    random.seed(3)
    together = builder.build_many(pools)
    random.seed(3)
    alone = [builder.build(pool) for pool in pools]

    assert together == alone
    assert [deck is None for deck in together] == [False, False, True, False]
    assert builder.build_many([]) == []


def test_a_search_takes_the_whole_pool_when_it_lacks_nonland_cards(tmp_path):
    lands, nonlands = pool_of("l", 10), pool_of("n", 15)
    cards = card_tree(tmp_path, [*lands, *nonlands], lands=lands)
    deck = Builder.searching(tiny_scorer().eval(), cards).build([*lands, *nonlands])
    assert deck is not None
    assert deck[:25] == [*lands, *nonlands]


def test_a_search_runs_with_the_settings_given(monkeypatch, tmp_path):
    searches = []

    def search(scorer, embeddings, settings):
        searches.append(settings)
        return DeckSearch(scorer, embeddings, settings)

    monkeypatch.setattr("sealed.application.deck_building._builder.DeckSearch", search)
    pool = pool_of("a")
    Builder.searching(tiny_scorer().eval(), card_tree(tmp_path, pool), _SHORT_SEARCH).build(pool)
    assert searches == [_SHORT_SEARCH]


class _InPoolOrder:
    """A picker that ranks a pool's cards in the order it is given them."""

    config = DeckPickerConfig(embedding_dim=WIDTH)

    def __call__(self, cards, mask):
        ranks = torch.arange(cards.shape[1], 0, -1, dtype=torch.float32)
        return ranks.expand(cards.shape[0], -1), None


def test_lands_a_picker_ranks_high_take_basics_places(monkeypatch, tmp_path):
    """5 lands before the 23rd nonland card leave room for 12 basics."""
    monkeypatch.setattr(
        "sealed.application.deck_building._builder.load_picker",
        lambda _path, _device: _InPoolOrder(),
    )
    lands, nonlands = pool_of("l", 5), pool_of("n", 30)
    cards = card_tree(tmp_path, [*lands, *nonlands], lands=lands)
    deck = Builder.picking(tmp_path / "p.pt", cards).build([*lands, *nonlands])
    assert deck == [*nonlands[:23], *lands, *["Forest"] * 12]


def test_a_tree_without_embeddings_refuses_no_picker(tmp_path):
    cards = ConvertedCards(tmp_path)
    assert not Builder.picking(_picker_file(tmp_path / "p.pt"), cards).can_build(pool_of("a"))


def test_a_picker_of_another_width_is_refused(tmp_path):
    cards = card_tree(tmp_path / "cards", ["a1"])
    picker = _picker_file(tmp_path / "wide.pt", WIDTH + 16)
    with pytest.raises(ValueError) as refusal:
        Builder.picking(picker, cards)
    assert str(refusal.value) == (
        f"Picker checkpoint {picker} expects {WIDTH + 16}-wide card embeddings, but stored card "
        f"embeddings under {tmp_path / 'cards'} are {WIDTH}-wide. Re-run `sealed encode-cards` "
        "with the encoder this picker was trained on."
    )
