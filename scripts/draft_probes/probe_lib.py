"""Shared instrument for the draft-agent behaviour probes.

Everything in ``scripts/draft_probes/`` is inference-only: it replays recorded
picks from a ``drafts.jsonl`` corpus through a frozen draft-agent checkpoint and
reads the policy logits, optionally after **intervening** on the state (erasing a
token block, rewriting the CONTEXT numbers, transplanting another seat's POOL).

Three pieces, plus the inputs every probe shares (corpus, checkpoints, graders)
and the small colour and logit helpers several of them use:

- :class:`CardTable` — one shared ``name -> row`` embedding table over the
  corpus, built lazily from the ``.npz`` cache, plus the reverse ``row -> name``
  the analyses need (``draft_pick_states`` keeps only rows).
- :func:`iter_corpus_states` — every recorded pick of every seat matching a
  label filter, as :class:`PickSample` (a ``RawPickState`` plus provenance).
- :class:`PolicyRunner` — batched forward passes returning per-PACK logits, with
  an optional per-sample :class:`Intervention`.

States come from :func:`draft.domain.draft_state.build_state`, the oracle the
live tracker is pinned to, so a replayed state is the one the deployed policy saw
(see :func:`iter_corpus_states`).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import numpy as np
from draft_corpus_common import BASIC_LAND_TYPES, WUBRG, ColourResolver

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_geometry import DraftGeometry, DraftRecord
from draft.domain.draft_state import (  # the probes import the token types from here
    NUM_TYPES,
    TYPE_PACK,
    TYPE_PASSED,  # noqa: F401
    TYPE_POOL,
    TYPE_TAKEN,  # noqa: F401
    build_state,
)
from draft.infrastructure.draft_record_io import read_records
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator

# The draft agents the probes compare, by name, and the flag naming each checkpoint.
# gen4b is a second gen-4 run from the same base and the same hyper-parameters. The
# gap between two siblings is the noise floor: a gen-4 − gen-1 residual no larger
# than it is training-run variation, not learning.
AGENT_FLAGS = {
    "gen1": "--gen1-agent",
    "gen3": "--gen3-agent",
    "gen4": "--gen4-agent",
    "gen4b": "--gen4b-agent",
    "t3all": "--t3all-agent",
    "t3learner": "--t3learner-agent",
}
# The four agents most probes compare.
COMPARED = ("gen1", "gen3", "gen4", "gen4b")
AGENT_HELP = {
    "gen1": "The gen-1 draft agent (imitation).",
    "gen3": "The gen-3 draft agent.",
    "gen4": "The gen-4 draft agent (t2-all, decay 0.3), whose yardstick drafts are --corpus.",
    "gen4b": "The sibling gen-4 run (t2-all, no decay): the noise floor.",
    "t3all": "The gen-4 candidate trained against t3 opponents at every seat.",
    "t3learner": "The gen-4 candidate with a t3 learner in a t2 field.",
}


def add_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    """The recorded drafts replayed, and the converted cards with their embeddings."""
    parser.add_argument("--corpus", type=Path, required=True,
                        help="The drafts.jsonl replayed (the gen-4 agent's yardstick drafts).")
    add_cards_argument(parser)


def add_cards_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cards-path", type=Path, required=True,
                        help="Converted cards with their 512-dimension embeddings.")


def add_agent_arguments(parser: argparse.ArgumentParser,
                        names: Sequence[str] = COMPARED) -> None:
    """One required checkpoint flag per agent in ``names``."""
    for name in names:
        parser.add_argument(AGENT_FLAGS[name], type=Path, required=True, help=AGENT_HELP[name])


def agents(args: argparse.Namespace, names: Sequence[str] = COMPARED) -> dict[str, Path]:
    """``name -> checkpoint`` for ``names``, in that order, from their flags."""
    return {name: getattr(args, AGENT_FLAGS[name][2:].replace("-", "_")) for name in names}


def add_forge_hints_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--forge-hints", type=Path, required=True,
                        help="forge_hints.csv, written by scorer_probes/forge_hints.py.")


def add_card_values_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--card-values", type=Path, required=True,
                        help="t2_card_values.csv, written by scorer_probes/t2_marginal_values.py.")


def add_win_rates_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--win-rates", type=Path, required=True,
                        help="cards-win-rates.txt, the per-card win-rate labels.")

# Cards per booster in every corpus the battery reads.
PACK_SIZE = 15


class CardTable:
    """Lazy ``name -> row`` embedding table shared by every state in a run."""

    def __init__(self, cards_path: Path) -> None:
        self._locator = ConvertedCardLocator(cards_path)
        self._rows: list[np.ndarray] = []
        self.names: list[str] = []
        self._index: dict[str, int | None] = {}
        self.dim: int | None = None
        self.missing: set[str] = set()

    def index(self, name: str) -> int | None:
        """Row of ``name``, loading its ``.npz`` once; ``None`` if it has none."""
        cached = self._index.get(name, -1)
        if cached != -1:
            return cached
        emb = self._locator.load_embedding(name)
        if emb is None:
            self._index[name] = None
            self.missing.add(name)
            return None
        if self.dim is None:
            self.dim = int(emb.shape[0])
        row = len(self._rows)
        self._rows.append(np.asarray(emb, dtype=np.float32))
        self.names.append(name)
        self._index[name] = row
        return row

    def add_vector(self, vec: np.ndarray, name: str = "<synthetic>") -> int:
        """Stage a synthetic card vector (a block mean, an edited card) as a row."""
        if self.dim is None:
            self.dim = int(vec.shape[0])
        row = len(self._rows)
        self._rows.append(np.asarray(vec, dtype=np.float32))
        self.names.append(name)
        return row

    def matrix(self) -> np.ndarray:
        return np.stack(self._rows).astype(np.float32)


@dataclass(slots=True)
class PickSample:
    """One recorded pick: its state, plus who made it and in what draft."""

    draft_id: str
    seat: int
    label: str
    set_code: str
    state: RawPickState
    pack_names: list[str]
    taken_name: str

    @property
    def target(self) -> int:
        """Index into ``pack_names`` of the card actually taken, or -1."""
        try:
            return self.pack_names.index(self.taken_name)
        except ValueError:
            return -1


def iter_corpus_records(path: Path, limit: int | None = None) -> Iterator[DraftRecord]:
    """The first ``limit`` records of a ``drafts.jsonl`` (all when None)."""
    return islice(read_records(path), limit)


def _sample_from_state(
    record: DraftRecord, table: CardTable, seat_idx: int, label: str,
    set_code: str, state,
) -> PickSample | None:
    """Turn a :func:`build_state` ``DraftState`` into a tensorizable sample."""
    idx: list[int] = []
    types: list[int] = []
    packs_ago: list[int] = []
    pick_ago: list[int] = []
    pack_names: list[str] = []
    action_position = -1
    taken_name = state.pack_actions[state.target_index]
    for card in state.cards:
        row = table.index(card.name)
        if row is None:
            continue
        if card.token_type == TYPE_PACK:
            if card.name == taken_name:
                action_position = len(idx)
            pack_names.append(card.name)
        idx.append(row)
        types.append(card.token_type)
        packs_ago.append(card.packs_ago)
        pick_ago.append(card.pick_ago)
    if not pack_names:
        return None
    raw = RawPickState(
        card_idx=np.asarray(idx, dtype=np.int32),
        type_idx=np.asarray(types, dtype=np.int8),
        packs_ago=np.asarray(packs_ago, dtype=np.int8),
        pick_ago=np.asarray(pick_ago, dtype=np.int8),
        pack_number=state.pack_number,
        pick_number=state.pick_number,
        action_position=action_position,
    )
    return PickSample(
        draft_id=record.draft_id, seat=seat_idx, label=label,
        set_code=set_code, state=raw, pack_names=pack_names,
        taken_name=taken_name,
    )


def iter_corpus_states(
    path: Path,
    table: CardTable,
    *,
    labels: Sequence[str] | None = None,
    limit_drafts: int | None = None,
    require_deck: bool = False,
    clocks: Sequence[tuple[int, int]] | None = None,
) -> Iterator[PickSample]:
    """Yield every recorded pick of every seat whose agent label is in ``labels``.

    ``clocks`` restricts the walk to a list of ``(pack, pick)`` pairs. Building a
    state is the dominant cost of a probe that only wants a few of them, so a
    probe reading one pick per booster passes that pick rather than filtering 45
    states per seat afterwards.

    States come from :func:`draft.domain.draft_state.build_state`, the full-record
    oracle the live :class:`OnlineDraftStateTracker` is pinned to. That matters:
    replaying an argmax corpus through its own checkpoint reproduces 100 % of the
    recorded picks this way, against 97.7 % through the *trainers'* walk
    (:func:`iter_seat_pick_states`), which freezes a ``TAKEN`` card's recency at
    the moment it left the pack instead of recomputing it — the two disagree only
    when a card name recurs in a later pack.
    """
    wanted = set(labels) if labels is not None else None
    for record in iter_corpus_records(path, limit_drafts):
        geo = DraftGeometry.from_record(record)
        set_code = record.boosters[0].set_code if record.boosters else ""
        for seat_idx, seat in enumerate(record.seats):
            if wanted is not None and seat.agent not in wanted:
                continue
            if require_deck and not seat.deck:
                continue
            wanted_clocks = (
                [(p, i) for p in range(1, geo.packs + 1)
                 for i in range(1, geo.pack_size + 1)]
                if clocks is None else
                [(p, i) for p, i in clocks
                 if 1 <= p <= geo.packs and 1 <= i <= geo.pack_size]
            )
            for p, i in wanted_clocks:
                state = build_state(record, geo, seat_idx, p, i)
                sample = _sample_from_state(
                    record, table, seat_idx, seat.agent, set_code, state,
                )
                if sample is not None:
                    yield sample


Intervention = Callable[[PickSample], RawPickState]
"""Rewrites one sample's state before the forward pass. Must not mutate in place."""


def transplant_pool(donor_of: Callable[[PickSample], RawPickState]) -> Intervention:
    """Swap in another seat's POOL block, keeping the pack and the clock fixed.

    The causal form of every "does its pool change its pick" question. A donor
    drawn from the *same* ``(pack, pick)`` keeps the state on-manifold: pool size
    is a deterministic function of the clock, so a same-clock donor arrives with
    the right number of cards and the right recency spread, and only *which*
    cards the seat owns has changed.
    """

    def apply(sample: PickSample) -> RawPickState:
        st = sample.state
        donor = donor_of(sample)
        keep = st.type_idx != TYPE_POOL
        d = donor.type_idx == TYPE_POOL
        n_new = int(d.sum())
        pos = np.flatnonzero(keep).tolist()
        return replace(
            st,
            card_idx=np.concatenate([donor.card_idx[d], st.card_idx[keep]]),
            type_idx=np.concatenate([donor.type_idx[d], st.type_idx[keep]]),
            packs_ago=np.concatenate([donor.packs_ago[d], st.packs_ago[keep]]),
            pick_ago=np.concatenate([donor.pick_ago[d], st.pick_ago[keep]]),
            action_position=(
                n_new + pos.index(st.action_position)
                if st.action_position >= 0 and keep[st.action_position] else -1
            ),
        )

    return apply


def retype(src: int, dst: int) -> Intervention:
    """Relabel a block's token type, keeping every card and count untouched.

    The count-preserving way to ask whether the model uses a distinction rather
    than the cards themselves: POOL→TAKEN scrubs ownership, TAKEN→PASSED scrubs
    fate, and neither changes what the trunk averages over.
    """

    def apply(sample: PickSample) -> RawPickState:
        st = sample.state
        types = st.type_idx.copy()
        types[st.type_idx == src] = dst
        return replace(st, type_idx=types)

    return apply


def mean_substitute(
    *types: int, mean_row: int | Callable[[PickSample], int],
) -> Intervention:
    """Blank a block's card identities, keeping its token count and types.

    Deleting a block also changes how many tokens the trunk averages over, which
    moves every logit on its own. Substituting each of the block's cards for the
    corpus-mean card vector erases *which* cards they are and nothing else — the
    same design the scorer study's ablations use.
    """
    blank = set(types)
    if TYPE_PACK in blank:
        raise ValueError("cannot blank the PACK block: it holds the actions")
    getter = mean_row if callable(mean_row) else (lambda _s: mean_row)

    def apply(sample: PickSample) -> RawPickState:
        st = sample.state
        idx = st.card_idx.copy()
        idx[np.isin(st.type_idx, list(blank))] = getter(sample)
        return replace(st, card_idx=idx)

    return apply


def set_context(pack_number: int | None = None,
                pick_number: int | None = None) -> Intervention:
    """Rewrite the CONTEXT token's pack/pick index, leaving the cards alone."""

    def apply(sample: PickSample) -> RawPickState:
        st = sample.state
        return replace(
            st,
            pack_number=st.pack_number if pack_number is None else pack_number,
            pick_number=st.pick_number if pick_number is None else pick_number,
        )

    return apply


def zero_recency(*types: int) -> Intervention:
    """Set ``packs_ago`` / ``pick_ago`` to 0 on the given blocks (all cards look fresh)."""
    selected = list(types)

    def apply(sample: PickSample) -> RawPickState:
        st = sample.state
        sel = np.isin(st.type_idx, selected)
        packs_ago, pick_ago = st.packs_ago.copy(), st.pick_ago.copy()
        packs_ago[sel] = 0
        pick_ago[sel] = 0
        return replace(st, packs_ago=packs_ago, pick_ago=pick_ago)

    return apply


def load_agent(path: Path, device=None):
    """Load a checkpoint into an eval-mode model on ``device``; return (model, cfg)."""
    import torch

    from draft.domain.draft_agent_model import DraftAgentModel
    from draft.infrastructure.draft_agent_store import DraftAgentStore

    ckpt = DraftAgentStore().load_checkpoint(path)
    model = DraftAgentModel(ckpt.config)
    model.load_state_dict(ckpt.model_state_dict)
    model.eval()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, ckpt.config


class PolicyRunner:
    """Batched policy forward passes over :class:`PickSample` states."""

    def __init__(self, model, table: CardTable, device=None,
                 batch_size: int = 64) -> None:
        import torch

        self._torch = torch
        self._model = model
        self._table = table
        self._device = device or next(model.parameters()).device
        self._batch_size = batch_size
        self._emb: "torch.Tensor | None" = None

    def _embedding_matrix(self):
        torch = self._torch
        if self._emb is None or self._emb.shape[0] != len(self._table.names):
            self._emb = torch.from_numpy(self._table.matrix()).to(self._device)
        return self._emb

    def context_vectors(
        self,
        samples: Sequence[PickSample],
        intervention: Intervention | None = None,
    ) -> np.ndarray:
        """The trunk's CONTEXT-token output, one row per sample.

        The policy head never reads this token — it reads the PACK positions —
        and gen-3/gen-4 carry the critic head untrained, so in the deployed agent
        the CONTEXT token's output is a summary nothing consumes. That makes it
        the natural place to ask what the trunk has worked out about the draft:
        a probe fitted on it is reading the model's own state, not its choice.
        """
        return np.stack(self._run(samples, intervention, want="context"))

    def logits(
        self,
        samples: Sequence[PickSample],
        intervention: Intervention | None = None,
    ) -> list[np.ndarray]:
        """Per-sample PACK logits, in PACK-token order, one array per sample."""
        return self._run(samples, intervention, want="logits")

    def _run(self, samples, intervention, want) -> list[np.ndarray]:
        """One output per sample, in sample order.

        A state grows from ~15 tokens at pack 1 pick 1 to a few hundred by pack
        3, and each batch is padded to its longest member, so the batches are
        cut from a length-sorted view of the states. Padding is masked out:
        only the wall clock changes. Interventions run in sample order first,
        so one that draws random numbers draws them as it would unsorted.
        """
        states = [intervention(s) if intervention is not None else s.state
                  for s in samples]
        order = sorted(range(len(states)), key=lambda i: int(states[i].card_idx.shape[0]))
        out: list = [None] * len(states)
        for start in range(0, len(order), self._batch_size):
            batch = order[start:start + self._batch_size]
            for i, result in zip(batch, self._forward([states[i] for i in batch], want)):
                out[i] = result
        return out

    def _forward(self, states, want) -> list[np.ndarray]:
        """One batch of states through the policy: per-state PACK logits, or
        per-state CONTEXT-token outputs."""
        torch = self._torch
        emb = self._embedding_matrix()
        n_max = max(int(st.card_idx.shape[0]) for st in states)
        b = len(states)
        card_idx = np.zeros((b, n_max), dtype=np.int64)
        type_idx = np.zeros((b, n_max), dtype=np.int64)
        packs_ago = np.zeros((b, n_max), dtype=np.int64)
        pick_ago = np.zeros((b, n_max), dtype=np.int64)
        mask = np.zeros((b, n_max), dtype=bool)
        pack_no = np.zeros(b, dtype=np.int64)
        pick_no = np.zeros(b, dtype=np.int64)
        for i, st in enumerate(states):
            n = int(st.card_idx.shape[0])
            card_idx[i, :n] = st.card_idx
            type_idx[i, :n] = st.type_idx
            packs_ago[i, :n] = st.packs_ago
            pick_ago[i, :n] = st.pick_ago
            mask[i, :n] = True
            pack_no[i] = st.pack_number
            pick_no[i] = st.pick_number

        dev = self._device
        t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        inputs = (t(type_idx), t(packs_ago), t(pick_ago), t(mask), t(pack_no), t(pick_no))
        with torch.no_grad():
            card_emb = emb[t(card_idx)]
            if want == "context":
                return list(self._trunk_context(card_emb, *inputs))
            logits, _ = self._model(card_emb, *inputs)
        logits = logits.float().cpu().numpy()
        return [logits[i, np.flatnonzero(st.type_idx == TYPE_PACK)]
                for i, st in enumerate(states)]

    def _trunk_context(self, card_emb, type_idx, packs_ago, pick_ago,
                       card_mask, pack_number, pick_number) -> np.ndarray:
        """Re-run ``DraftAgentModel.forward`` up to the CONTEXT token's output."""
        torch = self._torch
        import torch.nn.functional as F

        model = self._model
        type_onehot = F.one_hot(type_idx, NUM_TYPES).to(card_emb.dtype)
        card_feat = torch.cat(
            [card_emb, type_onehot, model.packs_ago_embed(packs_ago),
             model.pick_ago_embed(pick_ago)], dim=-1,
        )
        x = model.input_projection(card_feat)
        ctx = (model.pack_number_embed(pack_number)
               + model.pick_number_embed(pick_number)).unsqueeze(1)
        x = torch.cat([ctx, x], dim=1)
        ctx_real = torch.zeros(x.size(0), 1, dtype=torch.bool, device=x.device)
        pad = torch.cat([ctx_real, ~card_mask], dim=1)
        for sab in model.sab_layers:
            x = sab(x, attn_padding_mask=pad)
        return x[:, 0, :].float().cpu().numpy()


def iter_runners(table: CardTable, batch_size: int, models: dict[str, Path]):
    """``(name, runner)`` per checkpoint on disk, one model resident at a time."""
    for name, ckpt in models.items():
        if not ckpt.exists():
            print(f"skip {name}: {ckpt} missing")
            continue
        model, _ = load_agent(ckpt)
        yield name, PolicyRunner(model, table, batch_size=batch_size)
        del model


def argmaxes(logits: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([int(np.argmax(ln)) for ln in logits])


def centred(logits: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Subtract each state's own mean: the only behavioural part of a logit."""
    return [ln - ln.mean() for ln in logits]


def replay_fidelity(samples: Sequence[PickSample], logits: Sequence[np.ndarray]) -> float:
    """Share of recorded picks the policy's argmax reproduces."""
    return float(np.mean([int(np.argmax(ln) == s.target)
                          for s, ln in zip(samples, logits) if s.target >= 0]))


def absolute_pick(state: RawPickState) -> int:
    """The pick's index across the whole draft, 1-based."""
    return (state.pack_number - 1) * PACK_SIZE + state.pick_number


def colour_weights(ids: frozenset) -> list[tuple[str, float]]:
    """A card's share of each colour, a gold card split evenly; ``C`` if colourless."""
    return [(c, 1.0 / len(ids)) for c in ids] if ids else [("C", 1.0)]


def deck_colour_shares(deck: Sequence[str], colours: ColourResolver) -> tuple[np.ndarray, int]:
    """A deck's WUBRG colour shares over its coloured cards, and how many those
    are; basics and other colourless cards carry no lane."""
    acc: Counter[str] = Counter()
    n = 0
    for name in deck:
        ids = colours(name)
        if ids:
            n += 1
            for c, w in colour_weights(ids):
                acc[c] += w
    return np.array([acc[c] / n if n else 0.0 for c in WUBRG]), n


def wg_ur(beta) -> float:
    """White-and-green over blue-and-red: the mean of a WUBRG-ordered
    coefficient vector's W and G entries minus that of its U and R."""
    return (beta[0] + beta[4]) / 2 - (beta[1] + beta[3]) / 2


def deck_lane(deck: Sequence[str], colours: ColourResolver) -> frozenset:
    """A built deck's top two colours by colour weight, basics excluded.

    A tie keeps the colour met first in deck order, unlike
    ``draft_corpus_common.top_two_colours``, which breaks ties by letter.
    """
    acc: dict[str, float] = {}
    for name in deck:
        if name in BASIC_LAND_TYPES:
            continue
        ids = colours(name)
        for c in ids:
            acc[c] = acc.get(c, 0.0) + 1.0 / len(ids)
    return frozenset(c for c, _ in sorted(acc.items(), key=lambda kv: -kv[1])[:2])


def pool_colour_fraction(state: RawPickState, colour_of_row: Sequence[frozenset]) -> np.ndarray:
    """The POOL block's WUBRG colour weight per pool card (colourless cards count
    in the denominator only); zeros for an empty pool."""
    rows = state.card_idx[state.type_idx == TYPE_POOL]
    frac = np.zeros(len(WUBRG))
    for r in rows:
        ids = colour_of_row[r]
        for c in ids:
            frac[WUBRG.index(c)] += 1.0 / len(ids)
    return frac / rows.size if rows.size else frac


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
