"""The draft probes that price the colours (d10, d11): the sentence comparing
two colour orders says what the orders show."""

from __future__ import annotations

from draft_probes.d11_winratecolour import order_agreement, ranked


def test_the_colours_are_ranked_best_first():
    assert ranked([0.1, -0.4, 0.0, -0.2, 0.3]) == ["G", "W", "B", "R", "U"]


def test_identical_orders_are_reported_as_one_order():
    order = list("WGBRU")
    assert order_agreement(order, order) == (
        "the games and the reward rank the colours in the same order.")


def test_a_swap_of_the_bottom_two_is_named_with_the_agreed_top():
    assert order_agreement(list("WGBRU"), list("WGBUR")) == (
        "the games and the reward agree on the top 3 colours (W > G > B) and"
        " swap R and U at the bottom.")


def test_a_swap_elsewhere_names_its_places():
    assert order_agreement(list("GRBWU"), list("GWBRU")) == (
        "the games and the reward agree on the top colour (G) and"
        " swap R and W (places 2 and 4).")


def test_any_other_difference_prints_both_orders_of_the_rest():
    assert order_agreement(list("WGBRU"), list("WGRUB")) == (
        "the games and the reward agree on the top 2 colours (W > G) and"
        " order the rest differently: B > R > U in the games, R > U > B in the reward.")
    assert order_agreement(list("WRBUG"), list("GWBRU")) == (
        "the games and the reward order the colours differently:"
        " W > R > B > U > G in the games, G > W > B > R > U in the reward.")
