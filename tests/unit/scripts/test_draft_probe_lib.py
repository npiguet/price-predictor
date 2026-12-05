"""The draft probes' shared instrument: which states a walk replays, how a
batch is padded, the colour shares, and one model resident at a time."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_geometry import Booster, Drafter, DraftGeometry, DraftRecord
from draft.domain.draft_state import TYPE_PACK, TYPE_POOL
from draft.infrastructure.draft_record_io import format_record_line

COLOURS = {"white": frozenset("W"), "azorius": frozenset("WU"), "relic": frozenset(),
           "red": frozenset("R"), "green": frozenset("G"), "gruul": frozenset("RG")}


def _table(missing: frozenset = frozenset()) -> pl.CardTable:
    table = pl.CardTable(Path("."))
    loads: list[str] = []

    def load_embedding(name):
        loads.append(name)
        return None if name in missing else np.full(3, float(len(name)))

    table._locator = SimpleNamespace(load_embedding=load_embedding)
    table.loads = loads
    return table


def _corpus(tmp_path: Path) -> Path:
    """Two drafts, two drafters, two packs of two; booster k holds ``c{k}a``, ``c{k}b``."""
    path = tmp_path / "drafts.jsonl"
    lines = []
    for d, agents in enumerate((("gen4", "gen1"), ("gen1", "gen4"))):
        seats = [Drafter(agent, [], 0.0) for agent in agents]
        boosters = [Booster("TST", [f"c{k}a", f"c{k}b"]) for k in range(4)]
        lines.append(format_record_line(DraftRecord(f"d{d}", "r", "t", seats, boosters)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_state_filter_keeps_the_labelled_drafters_and_the_clocks_the_geometry_has():
    geo = DraftGeometry(pod_size=2, packs=2, pack_size=2)
    states = pl.StateFilter(labels=["gen4"], clocks=[(1, 1), (2, 2), (3, 1), (1, 0)])
    assert states.keeps(Drafter("gen4", [], None))
    assert not states.keeps(Drafter("gen1", [], None))
    assert states.clocks_of(geo) == [(1, 1), (2, 2)]
    assert pl.StateFilter().clocks_of(geo) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert pl.StateFilter().keeps(Drafter("anyone", [], None))


def test_the_walk_replays_the_kept_drafters_draft_by_draft(tmp_path):
    samples = list(pl.iter_corpus_states(_corpus(tmp_path), _table(),
                                         pl.StateFilter(labels=["gen4"], limit_drafts=1)))
    assert [(s.draft_id, s.seat, s.label) for s in samples] == [("d0", 0, "gen4")] * 4
    assert [(s.state.pack_number, s.state.pick_number) for s in samples] == [
        (1, 1), (1, 2), (2, 1), (2, 2)]
    first = samples[0]
    assert first.set_code == "TST"
    assert first.pack_names[first.target] == first.taken_name
    assert first.state.action_position == int(np.flatnonzero(
        first.state.type_idx == TYPE_PACK)[first.target])


def test_cards_without_an_embedding_are_dropped_and_looked_up_once(tmp_path):
    table = _table(missing=frozenset({"c0b"}))
    samples = list(pl.iter_corpus_states(_corpus(tmp_path), table,
                                         pl.StateFilter(clocks=[(1, 1)], limit_drafts=1)))
    assert all("c0b" not in s.pack_names for s in samples)
    assert table.loads.count("c0b") == 1
    assert table.missing == {"c0b"}
    assert table.index("c0b") is None


def test_a_state_with_no_embedded_pack_card_is_skipped(tmp_path):
    table = _table(missing=frozenset({"c0a", "c0b"}))
    samples = list(pl.iter_corpus_states(_corpus(tmp_path), table,
                                         pl.StateFilter(clocks=[(1, 1)], limit_drafts=1)))
    assert [s.seat for s in samples] == [1]  # seat 0 opens booster 0 at pack 1 pick 1


def _state(cards, types, pack=1, pick=1) -> RawPickState:
    n = len(cards)
    return RawPickState(np.asarray(cards, np.int32), np.asarray(types, np.int8),
                        np.arange(n, dtype=np.int8), np.arange(n, dtype=np.int8) + 1,
                        pack, pick, 0)


def test_a_batch_is_zero_padded_to_its_longest_state_with_a_mask():
    card_idx, type_idx, packs_ago, pick_ago, mask, pack_no, pick_no = pl.pad_batch(
        [_state([4, 5], [1, 1], 1, 2), _state([7, 8, 9], [1, 0, 0], 2, 3)])
    assert card_idx.tolist() == [[4, 5, 0], [7, 8, 9]]
    assert type_idx.tolist() == [[1, 1, 0], [1, 0, 0]]
    assert packs_ago.tolist() == [[0, 1, 0], [0, 1, 2]]
    assert pick_ago.tolist() == [[1, 2, 0], [1, 2, 3]]
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    assert (pack_no.tolist(), pick_no.tolist()) == ([1, 2], [2, 3])
    ints = (card_idx, type_idx, packs_ago, pick_ago, pack_no)
    assert {a.dtype for a in ints} == {np.dtype(np.int64)}
    assert mask.dtype == bool


def test_a_gold_card_splits_evenly_across_its_colours():
    assert pl.colour_split(frozenset("WU")).tolist() == [0.5, 0.5, 0.0, 0.0, 0.0]
    assert pl.colour_split(frozenset()).tolist() == [0.0] * 5
    shares, coloured = pl.deck_colour_shares(["white", "azorius", "relic", "red"],
                                             COLOURS.__getitem__)
    assert coloured == 3
    assert np.allclose(shares, [1.5 / 3, 0.5 / 3, 0.0, 1 / 3, 0.0])
    shares, coloured = pl.deck_colour_shares(["relic"], COLOURS.__getitem__)
    assert (shares.tolist(), coloured) == ([0.0] * 5, 0)


def test_the_deck_lane_weighs_gold_cards_by_their_share_and_skips_basics():
    resolver = {**COLOURS, "Plains": frozenset("W")}.__getitem__
    # W leads; R and G tie at 1.5 each: the letter order picks G.
    deck = ["white", "white", "gruul", "red", "green", "Plains", "Plains"]
    assert pl.deck_lane(deck, resolver) == frozenset("WG")
    assert pl.deck_lane(["red"], resolver) == frozenset("R")
    assert pl.deck_lane(["relic"], resolver) == frozenset()


def test_the_pool_colour_fraction_counts_colourless_cards_in_the_denominator_only():
    colour_of_row = [frozenset("W"), frozenset("WU"), frozenset(), frozenset("G")]
    state = _state([0, 1, 2, 3], [TYPE_POOL, TYPE_POOL, TYPE_POOL, TYPE_PACK])
    assert pl.pool_colour_fraction(state, colour_of_row).tolist() == [0.5, 0.5 / 3, 0, 0, 0]
    empty = _state([3], [TYPE_PACK])
    assert pl.pool_colour_fraction(empty, colour_of_row).tolist() == [0.0] * 5


def test_each_runner_is_closed_before_the_next_checkpoint_loads(tmp_path, monkeypatch):
    seen = []

    def load_agent(path):
        seen.append([r._model for _, r in runners])  # the earlier runners' models
        return SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")])), None

    monkeypatch.setattr(pl, "load_agent", load_agent)
    for name in ("a", "b"):
        (tmp_path / name).touch()
    runners = []
    checkpoints = {"a": tmp_path / "a", "missing": tmp_path / "x", "b": tmp_path / "b"}
    for name, runner in pl.iter_runners(_table(), 4, checkpoints):
        runners.append((name, runner))
    assert [name for name, _ in runners] == ["a", "b"]
    assert seen == [[], [None]]


def _sample(state: RawPickState) -> pl.PickSample:
    return pl.PickSample("d0", 0, "gen4", "TST", state, ["a"], "a")


def test_a_work_item_carries_its_own_side_data_and_shares_the_recorded_state():
    recorded = _sample(_state([4, 5, 6], [TYPE_POOL, TYPE_POOL, TYPE_PACK]))
    first, second = recorded.carrying(7), recorded.carrying(8)
    assert (recorded.payload, pl.payload_of(first), pl.payload_of(second)) == (None, 7, 8)
    assert first.state is recorded.state
    blank = pl.mean_substitute(TYPE_POOL, mean_row=pl.payload_of)
    assert blank(first).card_idx.tolist() == [7, 7, 6]
    assert blank(second).card_idx.tolist() == [8, 8, 6]
    assert recorded.state.card_idx.tolist() == [4, 5, 6]


def test_a_carried_donor_state_feeds_the_pool_transplant():
    receiver = _sample(_state([4, 5, 6], [TYPE_POOL, TYPE_PACK, TYPE_PACK]))
    donor = _state([9, 8, 7], [TYPE_POOL, TYPE_POOL, TYPE_PACK])
    moved = pl.transplant_pool(pl.payload_of)(receiver.carrying(donor))
    assert moved.card_idx.tolist() == [9, 8, 5, 6]
    assert pl.payload_of(receiver.carrying(donor)) is donor  # a state payload is its own edit


def test_the_opening_boosters_are_read_once_per_distinct_pack(tmp_path):
    # Every seat opens its own booster at pack 1 pick 1; both drafts open the same two.
    samples = pl.p1p1_samples(_corpus(tmp_path), _table(), limit_drafts=None)
    assert [(s.draft_id, s.seat, sorted(s.pack_names)) for s in samples] == [
        ("d0", 0, ["c0a", "c0b"]), ("d0", 1, ["c1a", "c1b"])]
    assert len(pl.p1p1_samples(_corpus(tmp_path), _table(), limit_drafts=1)) == 2


def _pack(*names: str) -> pl.PickSample:
    state = _state(range(len(names)), [TYPE_PACK] * len(names))
    return pl.PickSample("d0", 0, "gen4", "TST", state, list(names), names[0])


def test_a_card_scalar_is_its_mean_centred_logit_over_the_packs_it_appears_in():
    scalar, appear = pl.card_scalars([_pack("a", "b"), _pack("b", "c")],
                                     [np.array([1.0, -1.0]), np.array([2.0, -2.0])])
    assert scalar == {"a": 1.0, "b": 0.5, "c": -2.0}
    assert appear == {"a": 1, "b": 2, "c": 1}


def test_the_static_order_agrees_when_its_best_card_is_the_pick_and_is_nan_on_an_unknown_card():
    states = [_pack("a", "b"), _pack("b", "c"), _pack("a", "x")]
    agree = pl.static_agreement(states, {"a": 1.0, "b": 0.5, "c": -2.0}, [0, 1, 0])
    assert agree[:2].tolist() == [1.0, 0.0]
    assert np.isnan(agree[2])
