"""The survey pass of ``build-corpus``: what every raw shard holds (FR-135).

Keyed on the provenance key rather than the ability text: folding every key to
its text needs the whole sidecar tree, so it happens once, in the main process.
Rarity, the legality mode table, the rule counts, the closed lists and the
game sets count the whole corpus (FR-141). Every record is tagged with the
catalogue's detectors (``tag_record``) as ``rule-counts`` tags it.

Where a game goes is decided once, over the whole corpus, after the survey
(:func:`effects.domain.stratum_placement.place_games`; research R3), so a
shard's records are buffered to the end of the shard (one JVM lifetime, which
no game outlives) and then split by what placement could still do with their
game:

- a game naming no held-out card whose game-disjoint draw keeps it out of the
  candidate pool, or that has a random player, trains whatever placement
  decides: its records fold into the :class:`TrainingSupply` here, and each
  tagged one is kept as a :class:`SurveyedRecord` for the rule budgets;
- a candidate game, a Forge-AI game of the pool or any game naming a held-out
  card (random-player games included: the card-disjoint stratum admits them,
  FR-059), keeps every kept record as a :class:`SurveyedRecord` and its rule
  inventory, and folds into the supply only once placement trains it.

``turn_action`` records are written to no stratum (FR-059): the survey counts
them by subkind and reads nothing else of them but their game's properties.
Nor is a record acting through an excluded card (``card_printings``) or an
altered copy of one: counted, tagged under ``refused``, and read for its
game's properties alone, so no budget, placement or rarity counts it.

A game whose shard holds no game-end marker (``turn_action`` /
``game_end``) was cut: a killed worker, a game or an end-of-game write
that threw. Its records are incomplete (no fired-trigger or mana record, maybe
a missing tail), so the survey drops it whole before any tally reads it,
counting it in :class:`CutTally`, and the write pass drops the same games
(:attr:`Survey.shard_cut`). The shard is read for its markers first
(``shard_io.ended_games``).
Both passes read through one :class:`WorkerContext`, so the refusal rule, the
held-out test, the tags and a record's cell cannot drift apart.
"""

from __future__ import annotations

import functools
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from effects.application.parallel_map import run_parallel
from effects.application.rule_counts import RuleCounts
from effects.domain.altered_card_scripts import altered_card_source
from effects.domain.card_printings import ExcludedCards
from effects.domain.closed_list_misses import closed_list_misses
from effects.domain.condition_balance import CONDITION_CLASSES, condition_key, read_condition
from effects.domain.corpus_curation import game_hash, record_hash
from effects.domain.corpus_manifest import SourceShard
from effects.domain.corpus_plan import (
    BuildCorpusError,
    Cell,
    Keys,
    TrainingSupply,
)
from effects.domain.corpus_types import RecordHash, RuleCell
from effects.domain.damage_step_keywords import KEYWORDS_BY_NAME, qualifying_observations
from effects.domain.effect_targets import unsupervised_kind
from effects.domain.output_list_survey import keywords_named, subtypes_named
from effects.domain.protection_copies import CopyDraw, protection_copy
from effects.domain.protection_model import PROTECTION_RULES, rules_offered
from effects.domain.protection_opportunities import qualify
from effects.domain.provenance import JOIN_GAP_KINDS, KeyResolution, ProvenanceKey, SourceTree
from effects.domain.record_quality import QualityDefect, record_refusal
from effects.domain.record_reading import RecordReading
from effects.domain.records import (
    CollectionMode,
    EffectRecord,
    RecordKind,
    acting_keys,
)
from effects.domain.rule_detectors import RuleSource, RuleTag, TagResult, counts_as_fork
from effects.domain.rule_output_carriage import carried_outputs
from effects.domain.sampling import SamplingClass, sampling_class
from effects.domain.split import HeldOutCards, record_names_held_out_card
from effects.domain.stratum_placement import PlacementRule, rule_test_eligible
from effects.domain.tally_merge import NOT_MERGED, merge_into

if TYPE_CHECKING:
    from effects.domain.damage_step_keywords import KeywordResolver
    from effects.domain.rule_catalogue import ScenarioCatalogue
    from effects.domain.rule_detectors import DetectorIndex
    from effects.infrastructure.sidecar_io import SidecarCache

logger = logging.getLogger(__name__)


# ── what both passes read with ──────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ReadConfig:
    """How both passes read and judge a record; pickled into every worker."""

    records_dir: Path
    #: Roots rather than a ``SidecarCache``, which does not pickle.
    sidecar_roots: dict[str, Path]
    #: ``--max-events-per-record``.
    max_events: int
    held_out: HeldOutCards
    seed: int
    #: ``rules/scenarios/`` as the build read it once (FR-060a); None tags
    #: nothing, as a catalogue declaring no detector would.
    catalogue: ScenarioCatalogue | None = None
    #: ``rule -> outputs`` the map names (FR-060a): what the survey checks
    #: each tagged record carries (``rule_output_carriage``).
    rule_outputs: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: The cards no sealed pool deals (``card_printings``): a record acting
    #: through one, or an altered copy of one, is written to no stratum.
    excluded: ExcludedCards = field(default_factory=ExcludedCards)


#: The source a tag is counted under when its record is one no stratum can
#: hold (a refused record, a ``turn_action`` record): a manifest-side tally
#: beside :class:`RuleSource`'s members, which name where a held record came from.
REFUSED_SOURCE = "refused"


def protection_hash(record_id: str, *, seed: int) -> RecordHash:
    """The hash a record's protection copies (FR-058) are planned under: a
    second, distinct entry beside the record's own in the rule budgets."""
    return record_hash(f"{record_id}~pc", seed=seed)


#: The source trees whose scripts are cards a sealed pool could deal, or
#: altered copies of them; a token script is neither.
_CARD_TREES = frozenset({SourceTree.CARDSFOLDER, SourceTree.ALTERED_CARD_SCRIPTS})


class WorkerContext:
    """One process's read side: its config, sidecar cache, resolver, detector
    index and memo, built lazily and kept for the context's life, so a process
    reads each sidecar once rather than once per shard. The cache is the
    process's own (:func:`~effects.infrastructure.converted_trees.process_sidecars`),
    so every context over the same roots in one process shares it."""

    def __init__(self, read: ReadConfig) -> None:
        from effects.infrastructure.shard_io import DecodeTally

        self.read = read
        #: What this context's reads met without stopping, until :meth:`ReadGaps.take`.
        self.decode_tally = DecodeTally()
        self._sidecars: SidecarCache | None = None
        self._resolver = None
        self._index: DetectorIndex | None = None
        self._held_text: dict[Keys, str | None] = {}
        self._altered_card_held: dict[str, bool] = {}
        self._excluded_scripts: dict[str, bool] = {}

    @property
    def sidecars(self) -> SidecarCache:
        if self._sidecars is None:
            from effects.infrastructure.converted_trees import process_sidecars

            self._sidecars = process_sidecars(self.read.sidecar_roots)
        return self._sidecars

    @property
    def resolver(self) -> KeywordResolver:
        if self._resolver is None:
            from effects.domain.damage_step_keywords import KeywordResolver

            self._resolver = KeywordResolver(self.sidecars)
        return self._resolver

    def tags(self, record: EffectRecord) -> TagResult:
        """The rules ``record`` shows, by the catalogue's detectors."""
        if self.read.catalogue is None:
            return TagResult()
        if self._index is None:
            from effects.domain.rule_detectors import DetectorIndex

            self._index = DetectorIndex.of(self.read.catalogue)
        from effects.domain.rule_detectors import tag_record

        return tag_record(record, self._index, self.sidecars)

    def records(self, shard: SourceShard) -> Iterator[EffectRecord]:
        from effects.infrastructure.shard_io import read_shard

        return read_shard(shard.path(self.read.records_dir), tally=self.decode_tally)

    def ended_games(self, shard: SourceShard) -> frozenset[str]:
        """The shard's games that wrote their game-end marker."""
        from effects.infrastructure.shard_io import ended_games

        return ended_games(shard.path(self.read.records_dir))

    def refusal(self, record: EffectRecord) -> QualityDefect | None:
        """The one refusal rule both passes apply."""
        return record_refusal(
            record, self.sidecars.resolution_of, max_events=self.read.max_events,
        )

    def admit(
        self, record: EffectRecord, refusals: RefusalTally,
    ) -> SamplingClass | None:
        """The record's sampling class, or None when :meth:`refusal` refuses
        it, which ``refusals`` then counts: both passes' first step after
        setting ``turn_action`` records aside, which have no class."""
        klass = sampling_class(record)
        defect = self.refusal(record)
        if defect is not None:
            refusals.note(record, klass, defect)
            return None
        return klass

    def cell_of(
        self, record: EffectRecord, mode_counts: Mapping[str, int] | None = None, *,
        reading: RecordReading | None = None,
    ) -> Cell:
        if reading is None:
            return Cell.of(record, self.sidecars, self.resolver, mode_counts)
        return Cell.read(reading, self.sidecars, self.resolver, mode_counts)

    def hash_of(self, record: EffectRecord) -> RecordHash:
        return record_hash(record.record_id, seed=self.read.seed)

    def protection_hash_of(self, record: EffectRecord) -> RecordHash:
        return protection_hash(record.record_id, seed=self.read.seed)

    def altered_card_prints_held_out(self, script_file: str) -> bool:
        """Whether an altered-card script's sidecar prints a held-out text on any
        line, as ``collect-altered-cards`` reads it; False for one with no sidecar
        (its keys resolve to no line, so no record acting through it trains)."""
        if script_file not in self._altered_card_held:
            try:
                lines = self.sidecars.get(script_file).lines
            except KeyError:
                lines = ()
            self._altered_card_held[script_file] = any(
                line.script_text and self.read.held_out.holds_text(line.script_text)
                for line in lines
            )
        return self._altered_card_held[script_file]

    def acts_through_excluded_card(self, record: EffectRecord) -> bool:
        """Whether any acting key of ``record`` is an excluded card's script or
        an altered copy of one: the one test both passes apply, so no stratum
        holds such a record and no budget counts it."""
        return any(self._excluded_script(key) for key in acting_keys(record))

    def _excluded_script(self, key: ProvenanceKey) -> bool:
        """Whether ``key``'s script is an excluded card's, named by its
        sidecar's ``card``: a card tree's script by its card, an altered card's
        by the card it was made from (``altered_card_source``). A token script,
        or a script with no sidecar, is no excluded card's."""
        script_file = key.script_file
        if script_file not in self._excluded_scripts:
            self._excluded_scripts[script_file] = self._names_excluded_card(key)
        return self._excluded_scripts[script_file]

    def _names_excluded_card(self, key: ProvenanceKey) -> bool:
        if not self.read.excluded.names or key.tree not in _CARD_TREES:
            return False
        try:
            card = self.sidecars.get(key.script_file).card
        except KeyError:
            return False
        if key.tree == SourceTree.ALTERED_CARD_SCRIPTS:
            card = altered_card_source(card)
        return card is not None and self.read.excluded.excludes(card)

    def held_out_text(self, keys: Keys) -> str | None:
        """The held-out script text these acting keys resolve to, normalized,
        or None. Always the script surface, whatever ``--vocab-path`` says,
        since that is the surface the holdout is chosen on."""
        if not keys or not self.read.held_out.keys:
            return None
        if keys not in self._held_text:
            self._held_text[keys] = self.read.held_out.text_acted_through(
                keys, self.sidecars.script_text,
            )
        return self._held_text[keys]


# ── the tallies ─────────────────────────────────────────────────────────


@dataclass(slots=True)
class RefusalTally:
    """Records the quality rules refused (FR-148), by reason, by sampling class
    (the axis ``MAX_REFUSED_SHARE`` is judged on), by both (the manifest's
    ``quality_dropped_by_class``) and, for the two join refusals, by script,
    so a stale sidecar names the cards it costs."""

    by_reason: Counter[QualityDefect] = field(default_factory=Counter)
    by_class: Counter[SamplingClass] = field(default_factory=Counter)
    by_reason_and_class: Counter[tuple[QualityDefect, SamplingClass]] = field(
        default_factory=Counter)
    textless_scripts: Counter[str] = field(default_factory=Counter)
    unjoinable_scripts: Counter[str] = field(default_factory=Counter)

    def note(
        self, record: EffectRecord, klass: SamplingClass, defect: QualityDefect,
    ) -> None:
        self.by_reason[defect] += 1
        self.by_class[klass] += 1
        self.by_reason_and_class[defect, klass] += 1
        if defect is QualityDefect.NO_ACTING_TEXT:
            self.textless_scripts[acting_keys(record)[0].script_file] += 1
        elif defect is QualityDefect.UNJOINABLE_KEY:
            self.unjoinable_scripts[acting_keys(record)[0].script_file] += 1


@dataclass(slots=True)
class RarityTally:
    """Records and distinct games per acting-key tuple, over the whole corpus
    rather than the training stratum (FR-141)."""

    key_records: Counter[Keys] = field(default_factory=Counter)
    key_games: dict[Keys, set[int]] = field(default_factory=dict)

    def note(self, keys: Keys, game_id: str) -> None:
        self.key_records[keys] += 1
        self.key_games.setdefault(keys, set()).add(game_hash(game_id))


@dataclass(slots=True)
class GameTally:
    """Which games the corpus holds, and what placement reads about each."""

    #: Games holding at least one record the quality rules keep.
    games: set[str] = field(default_factory=set)
    #: Refused records included: the game played the card either way.
    held_out: set[str] = field(default_factory=set)
    #: Games any of whose records carries ``random_player``.
    random_player: set[str] = field(default_factory=set)
    #: Games holding a qualifying combat for a ``--game-disjoint-keywords`` keyword.
    keyword_combat: set[str] = field(default_factory=set)
    #: Held-out text -> games holding a resolution record acting through it,
    #: which the card-disjoint cap counts (FR-142).
    held_out_text_games: dict[str, set[str]] = field(default_factory=dict)


@dataclass(slots=True)
class CutTally:
    """Gen-3 games whose shard holds no game-end marker, dropped whole."""

    games: set[str] = field(default_factory=set)
    #: Their records, turn actions included.
    records: int = 0


@dataclass(frozen=True, slots=True)
class SurveyedRecord:
    """One kept record as the rule budgets, placement and the supply fold read it.

    ``cell`` is the survey's, its legality modes not yet folded; ``tags``
    every rule the detectors tag, budgeted or not (an unbudgeted rule is still
    counted); ``protection`` the budgeted protection rules the record offers
    (FR-058), planned under ``protection_hash`` as a record of their own.
    """

    game: str
    record_hash: RecordHash
    klass: SamplingClass
    cell: Cell
    keys: Keys
    tags: tuple[RuleCell, ...]
    source: RuleSource
    #: Acts through a held-out text: never trains, even in a training game.
    held_out_text: bool = False
    protection: tuple[str, ...] = ()
    protection_hash: RecordHash = 0


@dataclass(slots=True)
class ReadGaps:
    """What reading shards met without stopping, as a pool worker hands it
    back with each shard's result and the parent sums it (``merge_into``):
    the decode tally (``shard_io.DecodeTally``: ``(member, repr of the value)
    -> times read`` outside the wire's closed lists, and each shard a damaged
    last gzip member ended) and the sidecar cache's join gaps
    (``sidecar_io.JoinGaps``: keys read as no line, by script file or tree)."""

    off_list: Counter[tuple[str, str]] = field(default_factory=Counter)
    damaged_tails: list[str] = field(default_factory=list)
    unresolved: Counter[str] = field(default_factory=Counter)
    undescribed: Counter[str] = field(default_factory=Counter)
    unconfigured: Counter[str] = field(default_factory=Counter)
    ambiguous: Counter[str] = field(default_factory=Counter)
    runtime_only: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)

    @classmethod
    def take(cls, context: WorkerContext) -> ReadGaps:
        """What ``context``'s reads and its sidecars met since the last take."""
        decode, gaps = context.decode_tally.take(), context.sidecars.take_join_gaps()
        return cls(Counter(decode.off_list), list(decode.damaged_tails),
                   *(Counter(getattr(gaps, kind)) for kind in JOIN_GAP_KINDS))

    def __bool__(self) -> bool:
        return bool(self.off_list or self.damaged_tails
                    or any(getattr(self, kind) for kind in JOIN_GAP_KINDS))


@dataclass(slots=True)
class ShardSurvey:
    """One shard's contribution, or every shard's folded into
    :attr:`Survey.totals`. Plain data, so it pickles back cheaply."""

    shard: SourceShard = field(metadata=NOT_MERGED)
    #: Records of games that train whatever placement decides.
    supply: TrainingSupply
    records: int = 0
    rarity: RarityTally = field(default_factory=RarityTally)
    games: GameTally = field(default_factory=GameTally)
    refusals: RefusalTally = field(default_factory=RefusalTally)
    #: Records per class the quality rules keep, the refusal guard's other half.
    kept: Counter[SamplingClass] = field(default_factory=Counter)
    mode_counts: Counter[str] = field(default_factory=Counter)
    #: Records per class acting through a held-out text in a game naming no
    #: held-out card: never trained, wherever the game goes.
    held_out_text_dropped: Counter[SamplingClass] = field(default_factory=Counter)
    #: Tagged or protection-offering records of games that train whatever
    #: placement decides, held-out-text ones left out.
    tagged: list[SurveyedRecord] = field(default_factory=list)
    #: Every kept record of a candidate game.
    candidates: list[SurveyedRecord] = field(default_factory=list)
    #: ``(game, {(rule, polarity): records})`` per Forge-AI candidate game,
    #: over budgeted rules and rule-test-eligible tags.
    inventories: list[tuple[str, dict[RuleCell, int]]] = field(default_factory=list)
    #: Every record read, tagged as ``rule-counts`` tags it (FR-008).
    rule_counts: RuleCounts = field(default_factory=RuleCounts)
    #: ``(rule, output) -> tagged records carrying it`` over the map's
    #: outputs (``rule_output_carriage``): what makes an output effective.
    carried: Counter[tuple[str, str]] = field(default_factory=Counter)
    #: ``turn_action`` records by subkind, written to no stratum (FR-059).
    turn_actions: Counter[str] = field(default_factory=Counter)
    #: ``condition_balance.condition_key`` -> kept records (FR-056).
    condition_counts: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    #: The closed lists' names (FR-052, FR-053), read off every kept record.
    subtypes: set[str] = field(default_factory=set)
    keywords: set[str] = field(default_factory=set)
    #: ``(class, flag) -> kept records`` for the collection flags
    #: (:data:`RECORD_FLAGS`): how the class's records were collected.
    flags: Counter[tuple[str, str]] = field(default_factory=Counter)
    #: What reading the shard met without stopping.
    reading: ReadGaps = field(default_factory=ReadGaps)
    #: Events of kept records no output column reads, by kind, and the subtypes
    #: and keywords outside the closed output lists
    #: (``effect_targets.RecordTargets.unsupervised``).
    unsupervised: Counter[str] = field(default_factory=Counter)
    #: Gen-3 games with no game-end marker in the shard, dropped whole.
    cut: CutTally = field(default_factory=CutTally)
    #: Records acting through an excluded card, read for their game's
    #: properties and tags alone (``WorkerContext.acts_through_excluded_card``).
    excluded_card_records: int = 0


@dataclass(frozen=True, slots=True)
class Survey:
    """What the whole corpus holds: every shard's survey folded together, and
    what only the fold can see."""

    #: Its ``shard`` is blank; ``supply`` counts the records of games that
    #: train whatever placement decides, its legality cells folded into their
    #: families, which only the whole corpus's mode counts can decide
    #: (:func:`merge_surveys`). Candidate games fold in after placement.
    totals: ShardSurvey
    shards: tuple[SourceShard, ...]
    #: Per top-level source directory (FR-149): held-out games in a depleted
    #: directory are a collection leak nothing else would notice.
    games_by_source: dict[str, int] = field(default_factory=dict)
    held_out_games_by_source: dict[str, int] = field(default_factory=dict)
    #: Games found in more than one shard, each planned from one shard's view
    #: and so possibly counted toward training slots it never fills.
    split_games: int = 0
    #: Shard name -> the games it holds a kept record of: what the write pass
    #: hands each shard's worker of the copy map.
    shard_games: dict[str, frozenset[str]] = field(default_factory=dict)
    #: Shard name -> the records the survey read in it: the write pass writes
    #: none past them (a shard grown between the passes).
    shard_records: dict[str, int] = field(default_factory=dict)
    #: Shard name -> its cut games, which the write pass drops as the survey
    #: did, whatever the shard holds by then.
    shard_cut: dict[str, frozenset[str]] = field(default_factory=dict)


# ── the pass ────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class SurveyConfig:
    """What every survey worker needs, sent once to each process."""

    read: ReadConfig
    #: How many smallest hashes the supply keeps per cell and key.
    heap_cap: int
    #: The candidate pool's draw (``PlacementRule.in_pool``).
    placement: PlacementRule
    #: In gate 2's spelling (FR-045).
    game_disjoint_keywords: tuple[str, ...] = ()
    #: The rules the map marks ``trained``: what the inventories count and
    #: which protection copies can be planned (FR-054, FR-058).
    budgeted: frozenset[str] = frozenset()
    #: Forge's keywords in ``normalize_keyword``'s spelling, for the closed
    #: keyword list (``output_list_survey.keywords_named``).
    known_keywords: frozenset[str] = frozenset()


#: The collection flags the manifest counts per class (``record_flags``).
RECORD_FLAGS: tuple[str, ...] = ("fork", "interventional", "directed", "aimed", "degraded")


def _unsupervised_of(reading: RecordReading) -> Counter[str]:
    """``RecordTargets.unsupervised`` of a kept record; the full derivation only
    where an event names no output column, since the closed-list misses are
    all the cheap read finds otherwise."""
    record = reading.record
    if any(unsupervised_kind(event) for event in record.payload.all_events()):
        return reading.targets.unsupervised
    return closed_list_misses(record)


def record_flags(record: EffectRecord) -> tuple[str, ...]:
    """The collection flags ``record`` carries, of :data:`RECORD_FLAGS`."""
    held = {
        "fork": record.fork,
        "interventional": record.interventional,
        "directed": record.directed is not None,
        "aimed": record.aimed_at is not None,
        "degraded": record.mode is CollectionMode.DEGRADED,
    }
    return tuple(flag for flag in RECORD_FLAGS if held[flag])


class SurveyWorker:
    """One process's survey side: the config, and the read context every shard
    it surveys shares. Built once per process by :func:`run_parallel`."""

    def __init__(self, config: SurveyConfig) -> None:
        self.config = config
        self.context = WorkerContext(config.read)

    def survey(self, shard: SourceShard) -> ShardSurvey:
        """One shard's survey, its games split at the end of the shard, with
        what reading it met without stopping."""
        ReadGaps.take(self.context)
        surveyor = _ShardSurveyor(self.config, self.context, ShardSurvey(
            shard=shard, supply=TrainingSupply(self.config.heap_cap),
        ), ended=self.context.ended_games(shard))
        for record in self.context.records(shard):
            surveyor.observe(record)
        out = surveyor.finish()
        out.reading = ReadGaps.take(self.context)
        return out


class _Fate(StrEnum):
    """What placement can still do with a game, as the survey sees it."""

    TRAINS = "trains"
    CANDIDATE = "candidate"


@dataclass(frozen=True, slots=True)
class _PendingRecord:
    """A kept record, split once its game's fate and source are known."""

    game: str
    klass: SamplingClass
    cell: Cell
    keys: Keys
    value: int
    #: Never trains, even in a training game.
    acts_through_held_out_text: bool
    tags: tuple[RuleTag, ...]
    #: Rule-test-eligible ``(rule, polarity)`` cells over budgeted rules.
    eligible: tuple[RuleCell, ...]
    #: Counts under ``RuleSource.FORK`` (``counts_as_fork``).
    fork: bool
    aimed: bool
    protection: tuple[str, ...]
    protection_hash: RecordHash


class _ShardSurveyor:
    """One shard's survey in progress: every record observed, then every game split."""

    def __init__(
        self, config: SurveyConfig, context: WorkerContext, out: ShardSurvey,
        ended: frozenset[str] | None = None,
    ) -> None:
        self.config = config
        self.context = context
        self.out = out
        #: The shard's games that wrote their marker; None judges none cut.
        self.ended = ended
        self.keyword_rows = tuple(
            KEYWORDS_BY_NAME[name] for name in config.game_disjoint_keywords
            if name in KEYWORDS_BY_NAME
        )
        self.protection_rules = frozenset(config.budgeted) & PROTECTION_RULES
        self.pending: list[_PendingRecord] = []
        #: ``(game, fork, aimed, tags, held)`` of every tagged record read,
        #: counted once the game's source is known; ``held`` is False for a
        #: record no stratum can hold, counted under ``refused`` whatever its game.
        self.counted: list[tuple[str, bool, bool, tuple[RuleTag, ...], bool]] = []

    def observe(self, record: EffectRecord) -> None:
        self.out.records += 1
        if self._cut(record):
            self.out.cut.games.add(record.game_id)
            self.out.cut.records += 1
            return
        self._note_game_properties(record)
        reading = RecordReading(record)
        turn_action = record.kind is RecordKind.TURN_ACTION
        excluded = not turn_action and self.context.acts_through_excluded_card(record)
        klass = None if turn_action or excluded else self.context.admit(
            record, self.out.refusals)
        found = self._count_tags(reading, held=klass is not None)
        if turn_action:
            self.out.turn_actions[str(record.subkind)] += 1
            return
        if excluded:
            self.out.excluded_card_records += 1
            return
        if klass is None:
            return
        self.out.kept[klass] += 1
        self.out.flags.update((str(klass), flag) for flag in record_flags(record))
        if self._runtime_only(record):
            self.out.flags[str(klass), "runtime_only"] += 1
        self.out.unsupervised.update(_unsupervised_of(reading))
        self.pending.append(self._kept(reading, klass, found))

    def _cut(self, record: EffectRecord) -> bool:
        """A record of a game with no game-end marker in the shard."""
        return self.ended is not None and record.game_id not in self.ended

    def _runtime_only(self, record: EffectRecord) -> bool:
        """A kept resolution acting only through keys the join reads as
        runtime-only traits: no line, yet a real ability (``KeyResolution``)."""
        if record.kind is not RecordKind.RESOLUTION or not record.ability:
            return False
        try:
            found = {self.context.sidecars.resolution_of(key) for key in record.ability}
        except KeyError:
            return False
        return KeyResolution.RUNTIME_ONLY in found and KeyResolution.LINE not in found

    def _note_game_properties(self, record: EffectRecord) -> None:
        """The keyword threshold, the random player and the held-out test:
        properties of the game (FR-046), so read before the quality check
        refuses the record."""
        game, games = record.game_id, self.out.games
        if record.random_player:
            games.random_player.add(game)
        if self._qualifies_for_keyword_combat(record):
            games.keyword_combat.add(game)
        if record_names_held_out_card(
            record, self.config.read.held_out, self.context.altered_card_prints_held_out,
        ):
            games.held_out.add(game)

    def _qualifies_for_keyword_combat(self, record: EffectRecord) -> bool:
        """A combat record of a game not yet marked, qualifying for one of the
        ``--game-disjoint-keywords`` rows."""
        if not self.keyword_rows or record.kind is not RecordKind.COMBAT:
            return False
        if record.game_id in self.out.games.keyword_combat:
            return False
        return bool(qualifying_observations(record, self.keyword_rows, self.context.resolver))

    def _count_tags(self, reading: RecordReading, *, held: bool) -> TagResult:
        """Tag the reading's record and count its tags; ``held`` is False for a
        record no stratum can hold (refused, excluded or a turn action), whose tags are
        counted under :data:`REFUSED_SOURCE` and no natural source."""
        record = reading.record
        found = self.context.tags(record)
        counts = self.out.rule_counts
        counts.not_countable |= found.not_countable
        counts.review |= {(record.record_id, tag.scenario) for tag in found.review}
        if found.tags:
            self.counted.append((record.game_id, counts_as_fork(record),
                                 record.aimed_at is not None, found.tags, held))
            self._note_carried(reading, found.tags)
        return found

    def _note_carried(self, reading: RecordReading, tags: tuple[RuleTag, ...]) -> None:
        """Which of each tagged rule's map outputs the reading's record carries."""
        record = reading.record
        if record.kind is RecordKind.TURN_ACTION:
            return
        outputs = self.config.read.rule_outputs
        for tag in tags:
            wanted = outputs.get(tag.rule)
            if not wanted:
                continue
            for output in carried_outputs(record, tag.outcome, wanted, targets=reading.targets):
                self.out.carried[tag.rule, output] += 1

    def _kept(
        self, reading: RecordReading, klass: SamplingClass, found: TagResult,
    ) -> _PendingRecord:
        """Count a kept record into the whole-corpus tallies; return it pending."""
        record = reading.record
        out, context, game = self.out, self.context, record.game_id
        out.games.games.add(game)
        cell = context.cell_of(record, reading=reading)
        out.mode_counts.update(cell.modes)
        keys = acting_keys(record)
        if keys:
            out.rarity.note(keys, game)
        held_text = context.held_out_text(keys)
        if held_text is not None and record.kind is RecordKind.RESOLUTION:
            out.games.held_out_text_games.setdefault(held_text, set()).add(game)
        self._note_lists(reading, klass)
        protection = self._protection(record)
        return _PendingRecord(
            game=game, klass=klass, cell=cell, keys=keys,
            value=context.hash_of(record),
            acts_through_held_out_text=held_text is not None,
            tags=found.tags,
            eligible=tuple(
                (tag.rule, tag.polarity) for tag in found.tags
                if tag.rule in self.config.budgeted and rule_test_eligible(record, tag)
            ),
            fork=counts_as_fork(record),
            aimed=record.aimed_at is not None,
            protection=protection,
            protection_hash=context.protection_hash_of(record) if protection else 0,
        )

    def _note_lists(self, reading: RecordReading, klass: SamplingClass) -> None:
        """The condition counts and the closed lists (FR-052, FR-053, FR-056)."""
        out, record = self.out, reading.record
        if klass in CONDITION_CLASSES:
            condition = read_condition(reading, self.context.sidecars)
            if condition is not None:
                out.condition_counts[condition_key(klass, condition)] += 1
        out.subtypes |= subtypes_named(record)
        out.keywords |= keywords_named(record, self.config.known_keywords)

    def _protection(self, record: EffectRecord) -> tuple[str, ...]:
        """The budgeted protection rules ``record``'s copies can be drawn for,
        each counted toward the outputs a copy drawn for it carries."""
        if not self.protection_rules:
            return ()
        opportunities = qualify(record, self.context.sidecars)
        offered = tuple(rule for rule in rules_offered(opportunities)
                        if rule in self.protection_rules)
        for rule in offered:
            self._note_protection_carried(record, opportunities, rule)
        return offered

    def _note_protection_carried(self, record: EffectRecord, opportunities, rule: str) -> None:
        """The outputs one protection copy of ``record`` drawn for ``rule``
        carries: the copies are synthetic, so no detector tags them, and
        their rule's effective outputs come from here."""
        wanted = self.config.read.rule_outputs.get(rule)
        if not wanted:
            return
        made = protection_copy(record, opportunities, CopyDraw(rule, random.Random(0), 0))
        if made is None:
            return
        for output in carried_outputs(made.record, made.outcome_entities, wanted):
            self.out.carried[rule, output] += 1

    def finish(self) -> ShardSurvey:
        random_player_games = self.out.games.random_player
        self._count_sources(random_player_games)
        # The records the tags were read on: a cut game's are not.
        self.out.rule_counts.records = self.out.records - self.out.cut.records
        candidates = self._candidate_games()
        inventories: dict[str, Counter[RuleCell]] = defaultdict(Counter)
        for pending in self.pending:
            self._place(pending, candidates, random_player_games, inventories)
        self.out.inventories = [
            (game, dict(inventory)) for game, inventory in sorted(inventories.items())
            if inventory
        ]
        return self.out

    def _place(
        self, pending: _PendingRecord, candidates: frozenset[str],
        random_player_games: set[str], inventories: dict[str, Counter[RuleCell]],
    ) -> None:
        """Send one pending record where its game's fate puts it: a candidate
        game's records and inventory wait for placement, a training game's
        fold into the supply unless they act through a held-out text."""
        fate = self._fate(pending.game, candidates)
        surveyed = self._surveyed(pending, random_player_games)
        if pending.acts_through_held_out_text and pending.game not in self.out.games.held_out:
            self.out.held_out_text_dropped[pending.klass] += 1
        if fate is _Fate.CANDIDATE:
            self.out.candidates.append(surveyed)
            inventories[pending.game].update(pending.eligible)
        elif not pending.acts_through_held_out_text:
            self._train(pending, surveyed)

    def _train(self, pending: _PendingRecord, surveyed: SurveyedRecord) -> None:
        self.out.supply.add(pending.cell, pending.keys, pending.value)
        if surveyed.tags or surveyed.protection:
            self.out.tagged.append(surveyed)

    def _count_sources(self, random_player_games: set[str]) -> None:
        """Every tag read, under the source its record came from."""
        counts = self.out.rule_counts.counts
        for game, fork, aimed, tags, held in self.counted:
            source = REFUSED_SOURCE if not held else str(RuleSource.of(
                fork=fork, aimed=aimed, random_player_game=game in random_player_games))
            for tag in tags:
                counts[tag.rule, str(tag.polarity), source] += 1

    def _candidate_games(self) -> frozenset[str]:
        """Games placement may put in a validation stratum: every one naming a
        held-out card, random-player games included (FR-059), and every other
        Forge-AI game of the candidate pool; the game-disjoint stratum keeps
        Forge-AI games only."""
        games, placement = self.out.games, self.config.placement
        return frozenset(
            game for game in games.games
            if game in games.held_out or (
                game not in games.random_player
                and placement.in_pool(game, keyword_combat=game in games.keyword_combat)
            )
        )

    def _fate(self, game: str, candidates: frozenset[str]) -> _Fate:
        return _Fate.CANDIDATE if game in candidates else _Fate.TRAINS

    def _surveyed(self, pending: _PendingRecord, random_player_games: set[str]) -> SurveyedRecord:
        return SurveyedRecord(
            game=pending.game, record_hash=pending.value, klass=pending.klass,
            cell=pending.cell, keys=pending.keys,
            tags=tuple((tag.rule, tag.polarity) for tag in pending.tags),
            source=RuleSource.of(fork=pending.fork, aimed=pending.aimed,
                                 random_player_game=pending.game in random_player_games),
            held_out_text=pending.acts_through_held_out_text,
            protection=pending.protection, protection_hash=pending.protection_hash,
        )


def merge_surveys(parts: Iterable[ShardSurvey], *, heap_cap: int) -> Survey:
    """Combine shard surveys into one corpus-wide picture, the supply's
    legality cells folded once every shard's mode counts are in."""
    total = ShardSurvey(shard=SourceShard(name="", size=0), supply=TrainingSupply(heap_cap))
    shards: list[SourceShard] = []
    games_by_source: dict[str, set[str]] = defaultdict(set)
    held_by_source: dict[str, set[str]] = defaultdict(set)
    shard_games: dict[str, frozenset[str]] = {}
    shard_records: dict[str, int] = {}
    shard_cut: dict[str, frozenset[str]] = {}
    split_games = 0

    for part in parts:
        shards.append(part.shard)
        split_games += len(part.games.games & total.games.games)
        merge_into(total, part)
        source = part.shard.source
        games_by_source[source] |= part.games.games
        held_by_source[source] |= part.games.held_out
        shard_games[part.shard.name] = frozenset(part.games.games)
        shard_records[part.shard.name] = part.records
        shard_cut[part.shard.name] = frozenset(part.cut.games)
    total.supply = total.supply.resolved(total.mode_counts)

    return Survey(
        totals=total,
        shards=tuple(sorted(shards, key=lambda s: s.name)),
        games_by_source={s: len(g) for s, g in games_by_source.items()},
        held_out_games_by_source={s: len(g) for s, g in held_by_source.items()},
        split_games=split_games,
        shard_games=shard_games,
        shard_records=shard_records,
        shard_cut=shard_cut,
    )


def run_survey(
    records_dir: Path,
    *,
    config: SurveyConfig,
    workers: int | None = None,
    progress_every: int = 50,
) -> Survey:
    """Survey every shard, in parallel, reporting progress as it goes."""
    from effects.infrastructure.shard_io import list_shards

    root = Path(records_dir)
    shards = list_shards(root)
    if not shards:
        raise BuildCorpusError(f"{root}: no shards to build a corpus from")
    logger.info("Surveying %d shard(s) under %s", len(shards), root)
    return merge_surveys(
        run_parallel(
            shards, SurveyWorker.survey, context=functools.partial(SurveyWorker, config),
            workers=workers, label="Surveyed", progress_every=progress_every,
        ),
        heap_cap=config.heap_cap,
    )
