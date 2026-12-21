"""Shared instrument for the draft-agent behaviour probes.

Everything in ``scripts/draft_probes/`` is inference-only: it replays recorded
picks from a ``drafts.jsonl`` corpus through a frozen draft-agent checkpoint and
reads the policy logits, optionally after **intervening** on the state (erasing a
token block, rewriting the CONTEXT numbers, transplanting another drafter's POOL).

Three pieces, plus the inputs every probe shares (corpus, checkpoints, graders)
and the small colour and logit helpers several of them use:

- :class:`CardTable` — one shared ``name -> row`` embedding table over the
  corpus, built lazily from the stored card embeddings, plus the reverse ``row -> name``
  the analyses need (``draft_pick_states`` keeps only rows).
- :func:`iter_corpus_states` — every recorded pick a :class:`StateFilter`
  keeps, as :class:`PickSample` (a ``RawPickState`` plus provenance).
- :class:`PolicyRunner` — batched forward passes returning per-PACK logits, with
  an optional per-sample :class:`Intervention`.

The context-free pick order d2 measures and d9 tracks across checkpoints is
here too: :func:`p1p1_samples`, :func:`card_scalars`, :func:`static_agreement`.

States come from :func:`draft.domain.draft_state.build_state`, the oracle the
live tracker is pinned to, so a replayed state is the one the deployed policy saw
(see :func:`iter_corpus_states`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import numpy as np
from draft_corpus_common import BASIC_LAND_TYPES, ColourResolver, ranked_colours

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_geometry import Drafter, DraftGeometry, DraftRecord
from draft.domain.draft_state import TYPE_PACK, TYPE_POOL, DraftState, PickPosition, build_state
from draft.infrastructure.draft_record_io import exit_2_on_missing_draft_field, read_records
from price_predictor.domain.value_objects import WUBRG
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
    "t3all": "The gen-4 candidate trained against t3 opponents at every drafter.",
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


def add_winnability_labels_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--winnability-labels", type=Path, required=True,
                        help="winnability-labels.txt, the winnability labels.")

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
        if name in self._index:
            return self._index[name]
        emb = self._locator.load_embedding(name)
        if emb is None:
            self.missing.add(name)
            row = None
        else:
            row = self._append(emb, name)
        self._index[name] = row
        return row

    def add_vector(self, vec: np.ndarray, name: str = "<synthetic>") -> int:
        """Stage a synthetic card embedding (a block mean, an edited card) as a row."""
        return self._append(vec, name)

    def _append(self, vec: np.ndarray, name: str) -> int:
        if self.dim is None:
            self.dim = int(vec.shape[0])
        self._rows.append(np.asarray(vec, dtype=np.float32))
        self.names.append(name)
        return len(self._rows) - 1

    def matrix(self) -> np.ndarray:
        return np.stack(self._rows).astype(np.float32)


@dataclass(frozen=True, slots=True)
class DrafterRef:
    """Which drafter of which draft a state belongs to, and which agent it is."""

    draft_id: str
    seat: int
    label: str
    set_code: str


@dataclass(slots=True)
class PickSample:
    """One recorded pick: its state, plus who made it and in what draft.

    ``payload`` is the side data one work item carries for its intervention
    (a donor state, a substitute row): see :meth:`carrying`.
    """

    draft_id: str
    seat: int
    label: str
    set_code: str
    state: RawPickState
    pack_names: list[str]
    taken_name: str
    payload: object = None

    @property
    def target(self) -> int:
        """Index into ``pack_names`` of the card actually taken, or -1."""
        try:
            return self.pack_names.index(self.taken_name)
        except ValueError:
            return -1

    def carrying(self, payload: object) -> PickSample:
        """This pick as one work item holding ``payload``, for an intervention
        to read back with :func:`payload_of`.

        A shallow copy: the state's arrays are shared, so one recorded pick can
        be several work items (one per donor, per arm) without copying them.
        A payload that is itself a ``RawPickState`` makes :func:`payload_of`
        the intervention: the work item is run on that state.
        """
        return replace(self, payload=payload)


def payload_of(sample: PickSample):
    """The side data a work item carries (see :meth:`PickSample.carrying`)."""
    return sample.payload


@dataclass(frozen=True)
class StateFilter:
    """Which recorded picks :func:`iter_corpus_states` replays.

    ``labels`` keeps the drafters whose agent label is among them (every drafter when
    None); ``limit_drafts`` reads only the corpus's first drafts (all when None);
    ``clocks`` keeps only those ``(pack, pick)`` pairs that exist in a draft's
    geometry (every pick when None).
    """

    labels: Sequence[str] | None = None
    limit_drafts: int | None = None
    clocks: Sequence[tuple[int, int]] | None = None

    def keeps(self, drafter: Drafter) -> bool:
        return self.labels is None or drafter.agent in self.labels

    def clocks_of(self, geo: DraftGeometry) -> list[tuple[int, int]]:
        """The ``(pack, pick)`` pairs walked in a draft of this geometry."""
        if self.clocks is None:
            return [(p, i) for p in range(1, geo.packs + 1) for i in range(1, geo.pack_size + 1)]
        return [(p, i) for p, i in self.clocks if 1 <= p <= geo.packs and 1 <= i <= geo.pack_size]


def iter_corpus_records(path: Path, limit: int | None = None) -> Iterator[DraftRecord]:
    """The first ``limit`` records of a ``drafts.jsonl`` (all when None); a
    record missing a field ends the probe with exit 2 and the message."""
    with exit_2_on_missing_draft_field():
        yield from islice(read_records(path), limit)


def _sample_from_state(ref: DrafterRef, table: CardTable, state: DraftState) -> PickSample | None:
    """Turn a :func:`build_state` ``DraftState`` into a tensorizable sample.

    Cards without an embedding are dropped; a state left with no PACK card is
    None. The action is the last PACK token carrying the taken card's name.
    """
    tokens = [(card, row) for card in state.cards if (row := table.index(card.name)) is not None]
    pack_names = [card.name for card, _ in tokens if card.token_type == TYPE_PACK]
    if not pack_names:
        return None
    taken_name = state.pack_actions[state.target_index]
    return PickSample(
        draft_id=ref.draft_id, seat=ref.seat, label=ref.label,
        set_code=ref.set_code, state=_raw_state(state, tokens, taken_name),
        pack_names=pack_names, taken_name=taken_name,
    )


def _raw_state(state: DraftState, tokens: list[tuple], taken_name: str) -> RawPickState:
    """The embedded ``tokens`` of ``state`` (``(card, row)`` pairs) as arrays."""
    return RawPickState(
        card_idx=np.asarray([row for _, row in tokens], dtype=np.int32),
        type_idx=np.asarray([card.token_type for card, _ in tokens], dtype=np.int8),
        packs_ago=np.asarray([card.packs_ago for card, _ in tokens], dtype=np.int8),
        pick_ago=np.asarray([card.pick_ago for card, _ in tokens], dtype=np.int8),
        pack_number=state.pack_number,
        pick_number=state.pick_number,
        action_position=max((j for j, (card, _) in enumerate(tokens)
                             if card.token_type == TYPE_PACK and card.name == taken_name),
                            default=-1),
    )


def iter_corpus_states(
    path: Path, table: CardTable, states: StateFilter = StateFilter(),
) -> Iterator[PickSample]:
    """Yield every recorded pick ``states`` keeps, draft by draft, drafter by drafter.

    ``StateFilter.clocks`` restricts the walk to a list of ``(pack, pick)``
    pairs. Building a state is the dominant cost of a probe that only wants a
    few of them, so a probe reading one pick per booster passes that pick
    rather than filtering 45 states per drafter afterwards.

    States come from :func:`draft.domain.draft_state.build_state`, the full-record
    oracle the live :class:`OnlineDraftStateTracker` is pinned to. That matters:
    replaying an argmax corpus through its own checkpoint reproduces 100 % of the
    recorded picks this way, against 97.7 % through the *trainers'* walk
    (:func:`iter_seat_pick_states`), which freezes a ``TAKEN`` card's recency at
    the moment it left the pack instead of recomputing it — the two disagree only
    when a card name recurs in a later pack.
    """
    for record in iter_corpus_records(path, states.limit_drafts):
        yield from _record_states(record, table, states)


def _record_states(record: DraftRecord, table: CardTable,
                   states: StateFilter) -> Iterator[PickSample]:
    geo = DraftGeometry.from_record(record)
    clocks = states.clocks_of(geo)
    set_code = record.boosters[0].set_code if record.boosters else ""
    kept = [(i, drafter) for i, drafter in enumerate(record.drafters) if states.keeps(drafter)]
    for seat_idx, drafter in kept:
        ref = DrafterRef(record.draft_id, seat_idx, drafter.agent, set_code)
        built = (_sample_from_state(ref, table,
                                    build_state(record, geo, PickPosition(seat_idx, p, i)))
                 for p, i in clocks)
        yield from (sample for sample in built if sample is not None)


Intervention = Callable[[PickSample], RawPickState]
"""Rewrites one sample's state before the forward pass. Must not mutate in place."""


def transplant_pool(donor_of: Callable[[PickSample], RawPickState]) -> Intervention:
    """Swap in another drafter's POOL block, keeping the pack and the clock fixed.

    The causal form of every "does its pool change its pick" question. A donor
    drawn from the *same* ``(pack, pick)`` keeps the state on-manifold: pool size
    is a deterministic function of the clock, so a same-clock donor arrives with
    the right number of cards and the right recency spread, and only *which*
    cards the drafter owns has changed.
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
    corpus-mean card embedding erases *which* cards they are and nothing else — the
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
    """Load a checkpoint into an eval-mode model on ``device``; return (model, cfg).

    A checkpoint missing an entry the draft agent requires ends the probe with
    exit 2 and the message naming it."""
    import torch

    from draft.infrastructure.draft_agent_store import DraftAgentStore
    from price_predictor.infrastructure.torch_checkpoint import exit_2_on_missing_entry

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with exit_2_on_missing_entry():
        model = DraftAgentStore().load_model(path, device)
    return model, model.config


# The per-token arrays of a state, in the order the model reads them.
TOKEN_FIELDS = ("card_idx", "type_idx", "packs_ago", "pick_ago")


def _pad_rows(rows: Sequence[np.ndarray], width: int) -> np.ndarray:
    out = np.zeros((len(rows), width), dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :row.shape[0]] = row
    return out


def pad_batch(states: Sequence[RawPickState]) -> tuple[np.ndarray, ...]:
    """A batch of states as the model's int64 inputs, padded to its longest state.

    ``(card_idx, type_idx, packs_ago, pick_ago, mask, pack_number, pick_number)``:
    the four token arrays zero-padded to ``(batch, longest)``, the boolean mask
    true on each state's own tokens, and the two clock numbers, one per state.
    """
    lengths = np.array([int(st.card_idx.shape[0]) for st in states])
    width = int(lengths.max())
    tokens = [_pad_rows([getattr(st, field) for st in states], width) for field in TOKEN_FIELDS]
    mask = np.arange(width)[None, :] < lengths[:, None]
    pack_number = np.array([st.pack_number for st in states], dtype=np.int64)
    pick_number = np.array([st.pick_number for st in states], dtype=np.int64)
    return (*tokens, mask, pack_number, pick_number)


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

    def close(self) -> None:
        """Drop the model and the staged embeddings, so their memory can go."""
        self._model = None
        self._emb = None

    def _embedding_matrix(self):
        torch = self._torch
        if self._emb is None or self._emb.shape[0] != len(self._table.names):
            self._emb = torch.from_numpy(self._table.matrix()).to(self._device)
        return self._emb

    def conpooled_vectors(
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
        return np.stack(self._run(samples, intervention, self._contexts))

    def logits(
        self,
        samples: Sequence[PickSample],
        intervention: Intervention | None = None,
    ) -> list[np.ndarray]:
        """Per-sample PACK logits, in PACK-token order, one array per sample."""
        return self._run(samples, intervention, self._pack_logits)

    def _run(self, samples, intervention, forward) -> list[np.ndarray]:
        """One output of ``forward`` per sample, in sample order.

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
            for i, result in zip(batch, forward([states[i] for i in batch])):
                out[i] = result
        return out

    def _inputs(self, states):
        """The padded batch on the device: card embeddings, then the other inputs."""
        tensors = [self._torch.from_numpy(a).to(self._device) for a in pad_batch(states)]
        return self._embedding_matrix()[tensors[0]], tensors[1:]

    def _contexts(self, states) -> list[np.ndarray]:
        """Per-state CONTEXT-token outputs of the trunk."""
        with self._torch.no_grad():
            card_emb, inputs = self._inputs(states)
            context = self._model.forward_features(card_emb, *inputs)[:, 0, :]
        return list(context.float().cpu().numpy())

    def _pack_logits(self, states) -> list[np.ndarray]:
        """Per-state policy logits at the PACK positions."""
        with self._torch.no_grad():
            card_emb, inputs = self._inputs(states)
            logits, _ = self._model(card_emb, *inputs)
        logits = logits.float().cpu().numpy()
        return [logits[i, np.flatnonzero(st.type_idx == TYPE_PACK)]
                for i, st in enumerate(states)]


def iter_runners(table: CardTable, batch_size: int, models: dict[str, Path]):
    """``(name, runner)`` per checkpoint on disk, one model resident at a time.

    Each runner is closed when the loop asks for the next one, before the next
    checkpoint loads, so a caller must not use a runner past its own iteration.
    """
    for name, ckpt in models.items():
        if not ckpt.exists():
            print(f"skip {name}: {ckpt} missing")
            continue
        runner = PolicyRunner(load_agent(ckpt)[0], table, batch_size=batch_size)
        yield name, runner
        runner.close()


def argmaxes(logits: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([int(np.argmax(ln)) for ln in logits])


def centred(logits: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Subtract each state's own mean: the only behavioural part of a logit."""
    return [ln - ln.mean() for ln in logits]


def replay_fidelity(samples: Sequence[PickSample], logits: Sequence[np.ndarray]) -> float:
    """Share of recorded picks the policy's argmax reproduces."""
    return float(np.mean([int(np.argmax(ln) == s.target)
                          for s, ln in zip(samples, logits) if s.target >= 0]))


def p1p1_samples(corpus: Path, table: CardTable, limit_drafts: int | None) -> list[PickSample]:
    """One sample per distinct opening booster, from every drafter of every draft.

    Boosters are deduped on their (sorted) card multiset: the P1P1 state holds
    nothing but the pack, so two drafters opening the same 15 cards are the same
    state and would double-count in the per-card average.
    """
    seen: set[tuple[str, ...]] = set()
    out: list[PickSample] = []
    for sample in iter_corpus_states(corpus, table, StateFilter(
            limit_drafts=limit_drafts, clocks=[(1, 1)])):
        key = tuple(sorted(sample.pack_names))
        if key not in seen:
            seen.add(key)
            out.append(sample)
    return out


def card_scalars(samples, cent) -> tuple[dict[str, float], Counter]:
    """Per-card mean centred P1P1 logit, plus how many boosters it appeared in."""
    total: defaultdict[str, float] = defaultdict(float)
    n: Counter = Counter()
    for s, c in zip(samples, cent):
        for name, v in zip(s.pack_names, c):
            total[name] += float(v)
            n[name] += 1
    return {k: total[k] / n[k] for k in total}, n


def static_agreement(states, scalar: dict[str, float], argmax) -> np.ndarray:
    """Per state: 1.0 when the best pack card by the context-free ``scalar`` is
    the policy's ``argmax`` pick, 0.0 when it is not, NaN when a pack card has
    no scalar."""
    agree = np.full(len(states), np.nan)
    for i, s in enumerate(states):
        vals = [scalar.get(n) for n in s.pack_names]
        if all(v is not None for v in vals):
            agree[i] = float(int(np.argmax(vals)) == argmax[i])
    return agree


def absolute_pick(state: RawPickState) -> int:
    """The pick's index across the whole draft, 1-based."""
    return (state.pack_number - 1) * PACK_SIZE + state.pick_number


def colour_split(ids: frozenset) -> np.ndarray:
    """A card's WUBRG weight vector, a gold card split evenly; zeros if colourless."""
    split = np.zeros(len(WUBRG))
    for c in ids:
        split[WUBRG.index(c)] = 1.0 / len(ids)
    return split


def _summed(splits) -> np.ndarray:
    """Element-wise sum of WUBRG vectors, added in order (zeros when empty)."""
    total = np.zeros(len(WUBRG))
    for split in splits:
        total += split
    return total


def deck_colour_shares(deck: Sequence[str], colours: ColourResolver) -> tuple[np.ndarray, int]:
    """A deck's WUBRG colour shares over its coloured cards, and how many those
    are; basics and other colourless cards carry no lane."""
    coloured = [ids for ids in map(colours, deck) if ids]
    total = _summed(map(colour_split, coloured))
    return (total / len(coloured) if coloured else total), len(coloured)


def wg_ur(beta) -> float:
    """White-and-green over blue-and-red: the mean of a WUBRG-ordered
    coefficient vector's W and G entries minus that of its U and R."""
    return (beta[0] + beta[4]) / 2 - (beta[1] + beta[3]) / 2


def colours_best_first(values) -> list[str]:
    """The colours of a WUBRG-ordered vector, its highest entry's first."""
    return [WUBRG[i] for i in np.argsort(-np.array(values))]


def deck_lane(deck: Sequence[str], colours: ColourResolver) -> frozenset:
    """A built deck's top two colours by colour weight, basics excluded.

    Ties are broken by colour letter, like ``draft_corpus_common.top_two_colours``
    (through the same ``ranked_colours``); the two differ in what they weigh: a
    gold card splits its one card here and counts once per colour there.
    """
    total = _summed(colour_split(colours(name)) for name in deck if name not in BASIC_LAND_TYPES)
    weights = Counter({c: w for c, w in zip(WUBRG, total) if w > 0})
    return frozenset(c for c, _ in ranked_colours(weights)[:2])


def pool_colour_fraction(state: RawPickState, colour_of_row: Sequence[frozenset]) -> np.ndarray:
    """The POOL block's WUBRG colour weight per pool card (colourless cards count
    in the denominator only); zeros for an empty pool."""
    rows = state.card_idx[state.type_idx == TYPE_POOL]
    frac = _summed(colour_split(colour_of_row[r]) for r in rows)
    return frac / rows.size if rows.size else frac
