"""The scorer probes' shared harness: the typed ``CardBook`` entry, the match
deck sampler, the deck bank and the (pool, deck) contexts."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
from scorer_probes import probe_lib as pl

from price_predictor.domain.card_text import ConvertedCardText
from sealed.domain import card_embedding_layout as layout
from sealed.domain.deterministic_features import parse_deterministic_features

TEXTS = {
    "Shivan Dragon": "name: shivan dragon\nmana cost: {4}{R}{R}\ntypes: creature dragon\n"
                     "power toughness: 5/5\nstatic: flying",
    "Murder": "name: murder\nmana cost: {1}{B}{B}\ntypes: instant\n"
              "spell[1]: destroy target creature.",
    "Boros Guildgate": "name: boros guildgate\ntypes: land gate\n"
                       "activated[1]: {T}: Add {R} or {W}.",
    "Kitchen Finks": "name: kitchen finks\nmana cost: {1}{G/W}{G/W}\ntypes: creature ouphe\n"
                     "power toughness: 3/2",
    "Fire // Ice": "name: fire\nmana cost: {1}{R}\ntypes: instant\n"
                   "spell[1]: fire deals 2 damage divided as you choose.\nALTERNATE\n"
                   "name: ice\nmana cost: {1}{U}\ntypes: instant\nspell[1]: tap target permanent.",
    "No Embedding": "name: no embedding\nmana cost: {W}\ntypes: instant",
}
LABELS = {"Shivan Dragon": 0.08, "Murder": None, "Kitchen Finks": 0.02, "Fire // Ice": 0.04}
WINNABILITY_LABELS = {name: {"shrunk_play_score": q} for name, q in LABELS.items()}


def _probe():
    texts = {n: ConvertedCardText(t) for n, t in TEXTS.items()}
    embs = {n: np.concatenate([np.full(4, float(i)), parse_deterministic_features(t)])
            for i, (n, t) in enumerate(texts.items()) if n != "No Embedding"}
    return SimpleNamespace(locator=SimpleNamespace(load_text=texts.get),
                           embedding=lambda n: None if pl.is_basic(n) else embs.get(n))


def test_an_entry_holds_the_card_its_deterministic_facts_and_its_label():
    info = pl.CardBook(_probe(), WINNABILITY_LABELS).get("Shivan Dragon")
    assert info.card.name == "shivan dragon"
    assert info.emb.dtype == np.float32 and info.emb.shape == (4 + layout.FEATURE_COUNT,)
    assert (info.is_land, info.mv, info.colors, info.produces) == (False, 6.0, {"R"}, frozenset())
    assert info.pips.tolist() == [0, 0, 0, 2, 0]
    assert info.is_creature and not info.is_removal and not info.hybrid
    assert (info.q, info.qv) == (0.08, None)


def test_unusable_cards_have_no_entry():
    book = pl.CardBook(_probe(), WINNABILITY_LABELS)
    assert book.get("Plains") is None
    assert book.get("No Embedding") is None
    assert book.get("Not A Card") is None


def test_hybrid_multiface_land_and_removal_flags():
    book = pl.CardBook(_probe(), WINNABILITY_LABELS)
    assert book.get("Kitchen Finks").hybrid
    assert book.get("Fire // Ice").is_multiface
    gate = book.get("Boros Guildgate")
    assert gate.is_land and gate.produces == {"R", "W"} and not gate.is_creature
    assert book.get("Murder").is_removal


@pytest.mark.parametrize(("fallback", "murder_qv"), [(0.0, 0.0), ("median", 0.04)])
def test_qv_falls_back_where_the_label_is_blank(fallback, murder_qv):
    book = pl.CardBook(_probe(), WINNABILITY_LABELS, q_fallback=fallback)
    assert book.get("Murder").q is None and book.get("Murder").qv == murder_qv
    assert book.get("Shivan Dragon").qv == 0.08


def test_median_label_skips_blank_labels():
    assert pl.median_label(WINNABILITY_LABELS) == 0.04
    assert pl.median_label({}) == 0.0


def test_colours_from_flags_or_from_pips():
    det = np.zeros(layout.FEATURE_COUNT)
    det[layout.COLOR_PIPS] = [0, 0, 1, 0, 0]
    det[layout.COLOR_FLAGS] = [0, 0, 0, 0, 0]        # devoid: no colour flag
    block = pl.DetBlock.of(np.concatenate([np.ones(3), det]))
    assert block.colours(pl.ColourSource.PIPS) == {"B"}
    assert block.colours(pl.ColourSource.FLAGS) == frozenset()


def test_det_block_reads_the_statline_generic_colour_count_and_mana_production():
    det = parse_deterministic_features(ConvertedCardText(TEXTS["Shivan Dragon"]))
    block = pl.DetBlock.of(np.concatenate([np.ones(3), det]))
    assert (block.generic, block.mana_value, block.power, block.toughness) == (4, 6, 5, 5)
    assert (block.n_colours, block.produces_any, block.is_land) == (1, False, False)
    gate = parse_deterministic_features(ConvertedCardText(TEXTS["Boros Guildgate"]))
    assert pl.DetBlock.of(gate).produces_any and pl.DetBlock.of(gate).is_land


def _match_file(tmp_path, rows):
    path = tmp_path / "matches.txt"
    lines = [f"t;r;{s};{ma};{mb};{'|'.join(a)};{'|'.join(b)};AAB;ABA;10"
             for s, ma, mb, a, b in rows]
    path.write_text("\n".join([*lines, "not a match line"]) + "\n", encoding="utf-8")
    return path


ROWS = [("S1", "gen4", "forge", ["Murder", "Plains"], ["Shivan Dragon"]),
        ("S1", "gen4", "gen4", ["Plains", "Murder"], ["Kitchen Finks"]),
        ("S2", "forge", "gen4", ["Fire // Ice"], ["Murder", "Shivan Dragon"])]


def test_match_decks_reads_sides_and_heads_and_skips_missing_files(tmp_path, capsys):
    path = _match_file(tmp_path, ROWS)
    decks = list(pl.match_decks([tmp_path / "nope.txt", path], sides="B", lines=2))
    assert [(d.method, d.set_code, d.cards, d.line) for d in decks] == [
        ("forge", "S1", ("Shivan Dragon",), 0), ("gen4", "S1", ("Kitchen Finks",), 1)]
    assert "missing:" in capsys.readouterr().out


def test_sample_match_decks_dedupes_by_nonbasic_key_within_the_quota(tmp_path):
    decks = pl.match_decks([_match_file(tmp_path, ROWS)])
    got = list(pl.sample_match_decks(decks, pl.DeckQuota(cap=1)))
    # line 1's Murder differs from line 0's only by a basic: one deck per method
    assert [(d.method, d.key) for d in got] == [("gen4", ("Murder",)),
                                                ("forge", ("Shivan Dragon",))]


def test_a_rejected_deck_takes_no_room_and_a_none_group_is_skipped(tmp_path):
    decks = list(pl.match_decks([_match_file(tmp_path, ROWS)]))
    quota = pl.DeckQuota(cap=lambda g: 2,
                         group=lambda d: d.set_code if d.set_code == "S1" else None)
    got = list(pl.sample_match_decks(decks, quota,
                                     make=lambda d: None if d.line == 0 else d.cards))
    assert got == [("Kitchen Finks",)]
    assert len(list(pl.sample_match_decks(decks))) == 5


def test_deck_bank_scores_each_distinct_deck_once_and_only_pending_ones():
    calls = []

    def score_matrices(mats, batch_size):
        calls.append(len(mats))
        return np.array([float(m.sum()) for m in mats])

    probe = SimpleNamespace(score_matrices=score_matrices)
    probe.score_streaming = lambda n, build, b=1024, label="": pl.Probe.score_streaming(
        probe, n, build, b, label)
    bank = pl.DeckBank(lambda n: None if n == "Bad" else np.full(2, float(len(n))))
    assert bank.add(["Ab", "Plains", "Abc"]) == bank.add(["Abc", "Ab"]) == 0
    assert bank.add(["Bad"]) is None and bank.add(["Island"]) is None
    bank.score_pending(probe, batch=1)
    assert bank.add(["Abcd"]) == 1
    bank.score_pending(probe, batch=1)
    assert calls == [1, 1] and bank.score(0) == 10.0 and bank.score(1) == 8.0
    assert bank.score_all(probe, [1, 0], transform=lambda m, i: m * i).tolist() == [8.0, 0.0]


def test_bank_matches_orients_winner_first_and_counts_refused_matches(tmp_path):
    rows = [*ROWS, ("S2", "gen4", "forge", ["Bad"], ["Murder"])]
    path = tmp_path / "m.txt"
    games = ["AAB", "BBA", "ABB", "AAA"]
    path.write_text("\n".join(f"t;r;{s};{ma};{mb};{'|'.join(a)};{'|'.join(b)};{g};ABA;10"
                              for (s, ma, mb, a, b), g in zip(rows, games)) + "\n",
                    encoding="utf-8")
    decided, _, _ = pl.decided_matches(path)
    bank = pl.DeckBank(lambda n: None if n == "Bad" else np.zeros(2))
    kept, dropped = pl.bank_matches(bank, decided)
    assert dropped == 1
    murder, shivan, finks, fire, both = (bank.add(d) for d in (
        ["Murder"], ["Shivan Dragon"], ["Kitchen Finks"], ["Fire // Ice"],
        ["Shivan Dragon", "Murder"]))
    assert kept == [pl.BankedMatch(murder, shivan, "forge vs gen4"),
                    pl.BankedMatch(finks, murder, "gen4 vs gen4"),
                    pl.BankedMatch(both, fire, "forge vs gen4")]


def test_match_index_positions_each_side_among_the_sorted_distinct_decks():
    matches = [pl.BankedMatch(7, 3, "a"), pl.BankedMatch(3, 9, "b"), pl.BankedMatch(9, 7, "a")]
    index = pl.MatchIndex.of(matches)
    assert index.decks == [3, 7, 9] and len(index) == 3
    assert index.win.tolist() == [1, 0, 2] and index.lose.tolist() == [0, 2, 1]
    assert index.margin(np.array([1.0, 2.0, 4.0])).tolist() == [1.0, -3.0, 2.0]


def test_per_pair_accuracy_is_sorted_by_pair_with_counts():
    got = pl.per_pair_accuracy(np.array([1.0, 0.0, 0.5, 1.0]), ["b", "a", "b", "b"])
    assert list(got) == ["a", "b"]
    assert got == {"a": {"n": 1, "acc": 0.0}, "b": {"n": 3, "acc": 2.5 / 3}}
    assert pl.method_pair("gen4", "forge") == pl.method_pair("forge", "gen4") == "forge vs gen4"


def test_round_robin_deals_one_line_per_set_in_turn():
    pools = [SimpleNamespace(set_code=s) for s in "AABBBC"]
    decks = [SimpleNamespace(set_code=s) for s in "AABBXC"]
    by_set = pl.lines_by_set(pools, decks)
    set_of = {i: s for s, lines in by_set.items() for i in lines}.get
    assert by_set == {"A": [0, 1], "B": [2, 3], "C": [5]}
    queue = pl.round_robin(by_set, random.Random(0))
    assert sorted(queue) == [0, 1, 2, 3, 5]
    assert {*map(set_of, queue[:3])} == {"A", "B", "C"}


def test_contexts_resolve_and_the_stream_counts_the_skipped_lines(tmp_path):
    (tmp_path / "pools.txt").write_text(
        "S1;Murder|Shivan Dragon|Kitchen Finks\nS1;Murder|No Embedding\nS1;Murder\n",
        encoding="utf-8")
    (tmp_path / "decks.txt").write_text(
        "gen4;S1;Murder|Shivan Dragon|Swamp\ngen4;S1;Murder\ngen4;S1;Murder\n", encoding="utf-8")
    book = pl.CardBook(_probe(), WINNABILITY_LABELS)
    stream = pl.ContextStream(book, pl.ContextCorpus(tmp_path / "pools.txt",
                                                     tmp_path / "decks.txt"),
                              random.Random(1))
    contexts = list(stream)
    assert stream.skipped == 2
    [ctx] = contexts
    assert (ctx.cid, ctx.deck, dict(ctx.avail)) == (0, ["Murder", "Shivan Dragon"],
                                                   {"Kitchen Finks": 1})
    assert ctx.main == ("R", "B") and ctx.n_colors == 2
