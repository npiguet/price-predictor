"""Deck: which of its cards count as basic lands, and when two decks are the same."""

from sealed.domain.deck import Deck


def test_nonbasic_cards_drops_every_basic_supertype_land():
    deck = Deck.of([
        "Grizzly Bears", "Forest", "Wastes", "Snow-Covered Island",
        "Snow-Covered Wastes", "Grizzly Bears", "Adarkar Wastes",
    ])

    assert deck.nonbasic_cards() == ["Grizzly Bears", "Grizzly Bears", "Adarkar Wastes"]


def test_decks_with_the_same_cards_in_another_order_are_equal_and_hash_equal():
    deck = Deck.of(["Grizzly Bears", "Forest", "Grizzly Bears", "Shock"])
    reordered = Deck.of(["Shock", "Grizzly Bears", "Forest", "Grizzly Bears"])

    assert deck == reordered
    assert hash(deck) == hash(reordered)
    assert len({deck, reordered}) == 1


def test_decks_with_different_copy_counts_differ():
    two_bears = Deck.of(["Grizzly Bears", "Grizzly Bears", "Forest"])
    two_forests = Deck.of(["Grizzly Bears", "Forest", "Forest"])

    assert two_bears != two_forests
