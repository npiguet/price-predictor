"""``collect-altered-cards``: play cards that never existed.

Real cards cluster (most damage spells deal 2, 3 or 4), so "deal 3 damage" can
be memorized as a phrase rather than read as a number. An altered card is a real
Forge script with one parameter changed, so its records differ from the
source card's only in the way the parameter differs.

Two rounds (root spec § 8.15). The untargeted round makes one altered card of every
eligible source script and plays rounds of decks, each altered card weighted by the
games it lacks, until every altered card has ``--altered-card-games`` games or has
retired. The steered round (``steered_altered_cards.py``) aims altered cards at the
(rule, polarity) pairs a ``rule-counts`` file shows short. An altered card's games
are counted from this run's own shards only.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from effects.application.collection_rounds import (
    RoundDecks,
    RoundPlan,
    play_rounds,
)
from effects.application.collector_common import (
    RANDOM_SEED,
    CollectorConfig,
    build_coverage_decks,
    collector_supervisor,
    record_damaged_shards,
)
from effects.application.directed_steering import DirectedSteering
from effects.application.shard_ledger import ShardLedger, ShardPass, read_records
from effects.domain.altered_card_rounds import (
    DEFAULT_ALTERED_CARD_GAMES,
    DEFAULT_NO_PROGRESS_ROUNDS,
    DEFAULT_STEER_ALTERED_CARDS,
    DEFAULT_STEER_FLOOR,
    DEFAULT_STEER_ITERATIONS,
    DEFAULT_STEER_MIN_GAIN,
    AlteredCardGames,
    AlteredCardRound,
    AlteredCardShardGames,
    altered_card_script_file,
    credit_games,
    missing_games,
)
from effects.domain.altered_card_scripts import (
    PerturbationKind,
    altered_card_digest,
    altered_card_name,
    is_multi_face,
    perturb,
    renamed_script,
    script_card_name,
    script_mana_cost,
)
from effects.domain.card_names import fold_card_name
from effects.domain.card_printings import ExcludedCards
from effects.domain.coverage import DeckCandidate, RoundCharge, is_complete
from effects.domain.directed_polarities import DirectedForkGames
from effects.domain.rule_outcomes import (
    CARD_TYPES,
    CONDITIONS,
    ProtectionQuality,
    QualityKind,
)
from effects.domain.split import HeldOutCards
from effects.infrastructure.altered_card_staging import claim_staging, unstage_altered_cards
from effects.infrastructure.one_shot_workers import write_altered_card_sidecars
from price_predictor.infrastructure.card_filenames import sanitize_card_name
from sealed.infrastructure.directed_fork_check import directed_fork_error
from sealed.infrastructure.effect_collection_flags import non_negative_int, positive_int

if TYPE_CHECKING:
    from effects.infrastructure.collector_connector import CollectorSupervisor

logger = logging.getLogger(__name__)

#: Shards between progress lines while a round's shards are counted.
PROGRESS_EVERY_SHARDS = 50


@dataclass
class CollectAlteredCardsConfig(CollectorConfig):
    #: The help names the default as typed, trailing slash and all.
    altered_card_scripts: Path = field(kw_only=True, metadata={"help": (
        "Where perturbed scripts are written, an inputs run "
        "(output/effects/<gen>/inputs/<run>/)"
    )})
    round: AlteredCardRound = field(default=AlteredCardRound.UNTARGETED, metadata={
        "type": AlteredCardRound, "help": (
            "untargeted: one altered card of every eligible script; steered: altered cards "
            "aimed at the short (rule, polarity) pairs of --rule-counts "
            "(default: %(default)s)"
        ),
    })
    altered_card_games: int = field(default=DEFAULT_ALTERED_CARD_GAMES, metadata={
        "type": positive_int,
        "help": "Games each altered card is played to (default: %(default)s)",
    })
    no_progress_rounds: int = field(default=DEFAULT_NO_PROGRESS_ROUNDS, metadata={
        "type": positive_int,
        "help": (
            "Rounds without a new game before an altered card retires "
            "(default: %(default)s)"
        ),
    })
    rule_counts: Path | None = field(default=None, metadata={"help": (
        "Steered only, required there: rule-counts over the corpus being "
        "collected, gen-3"
    )})
    steer_floor: int = field(default=DEFAULT_STEER_FLOOR, metadata={
        "type": positive_int,
        "help": "Records below which a (rule, polarity) is short (default: %(default)s)",
    })
    steer_altered_cards: int = field(default=DEFAULT_STEER_ALTERED_CARDS, metadata={
        "type": positive_int,
        "help": (
            "Altered cards per iteration, split over the short pairs by shortfall "
            "(default: %(default)s)"
        ),
    })
    steer_min_gain: int = field(default=DEFAULT_STEER_MIN_GAIN, metadata={
        "type": non_negative_int,
        "help": (
            "Records of its short polarity an iteration must add to keep a rule "
            "(default: %(default)s)"
        ),
    })
    steer_iterations: int = field(default=DEFAULT_STEER_ITERATIONS, metadata={
        "type": positive_int,
        "help": "Iterations of the steered round at most (default: %(default)s)",
    })
    #: The catalogue the steered round reads its short pairs, scenario cards
    #: and script edits from; no flag, as on build-corpus.
    rules_dir: Path = Path("rules")
    #: Supervisor run ids of earlier, interrupted runs into the same
    #: ``--effect-records`` (``--continues``, repeatable): their shards' games
    #: count before the first round, so a finished altered card is not replayed.
    continues: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.continues = tuple(self.continues or ())
    #: The base field, with the help an altered-card round needs: it seeds the
    #: perturbation as well as the decks.
    seed: int = field(default=RANDOM_SEED, metadata={
        "help": (
            "Seeds the perturbation and the deck build; a repeat run with the "
            "same seed perturbs alike and reuses the altered cards it wrote "
            "(default: %(default)s)"
        ),
    })


@dataclass(frozen=True, slots=True)
class GeneratedAlteredCard:
    """One perturbed script and where it came from.

    ``mana_cost`` is read off the script as written, since an altered card has no
    prose (FR-056); None for a script declaring none. ``fresh`` is False for a
    altered card whose file an earlier run wrote: it may have records already, so
    it is never deleted (FR-058b).
    """

    name: str
    source_card: str
    path: Path
    perturbation: str
    mana_cost: str | None = None
    fresh: bool = True
    #: The rule a steered altered card is aimed at; None in the untargeted round.
    rule: str | None = None

    def deck_candidate(self) -> DeckCandidate:
        """The deck candidate ``compute_basic_lands`` reads for this altered card."""
        return DeckCandidate(self.name, self.mana_cost)

    def games_unit(self) -> AlteredCardGames:
        """The unit its games are counted in, by its file in the altered-card tree."""
        return AlteredCardGames(
            name=self.name, script_file=altered_card_script_file(self.path.name), rule=self.rule,
        )


def write_altered_card(
    output_path: Path, card_name: str, lines: list[str], description: str,
) -> GeneratedAlteredCard:
    """File one changed script as an altered card: named by its digest (FR-058b),
    written unless a file of that name exists, which is then reused as it
    stands, because an earlier run's records join it by key. Aimed at no
    rule; the steered round names its rule on the result."""
    name = altered_card_name(card_name, altered_card_digest(lines))
    # The sanitized card name is the path a provenance key resolves to.
    path = Path(output_path) / f"{sanitize_card_name(name)}.txt"
    script = renamed_script(lines, name)
    fresh = not path.exists()
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(script) + "\n", encoding="utf-8")
    return GeneratedAlteredCard(
        name, card_name, path, description, mana_cost=script_mana_cost(script),
        fresh=fresh,
    )


#: Written by AlteredCardSidecarMain: every altered-card name Forge's card database
#: accepted, by the same lookup DeckMaterializer.resolve uses. Never a
#: ``.txt``: the whole altered-card tree is staged into Forge's custom-cards
#: directory, where Forge reads every ``.txt`` as a card script, and a list of
#: names with no ``Name:`` line stops every Forge startup.
LOADABLE_FILE = "loadable.lst"


def loadable_altered_cards(
    generated: list[GeneratedAlteredCard], altered_card_scripts: Path,
) -> list[GeneratedAlteredCard]:
    """The generated altered cards Forge's card database actually holds.

    A perturbation can produce a script Forge declines to load, which still
    gets a sidecar, and a decks-only round refuses a whole deck naming one.
    A missing list raises: no list is no evidence.
    """
    listing = Path(altered_card_scripts) / LOADABLE_FILE
    if not listing.is_file():
        raise FileNotFoundError(
            f"{listing}: AlteredCardSidecarMain writes the loadable-name list "
            "beside the altered-card scripts, and without it there is no way to "
            "tell which perturbations Forge accepted. Rebuild the connector "
            "JAR (cd forge-connector && mvn install -DskipTests)."
        )
    accepted = {
        line.strip() for line in listing.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    return [altered_card for altered_card in generated if altered_card.name in accepted]


#: The rare protection qualities a protection keyword's quality is swapped to
#: (FR-058), spelled as :attr:`ProtectionQuality.fragment` spells them, so a
#: altered card's keyword line reads as a protection copy's and a protection fork's
#: grant do. Every card type, every condition, everything, and the creature
#: types limited decks field most: a whitelist rather than any parsed value,
#: because a generated quality Forge cannot read as a filter fails to load.
PROTECTION_QUALITY_WHITELIST: tuple[str, ...] = (
    *(ProtectionQuality(QualityKind.CARD_TYPE, t).fragment for t in CARD_TYPES),
    *(ProtectionQuality(QualityKind.CREATURE_TYPE, t).fragment for t in (
        "angel", "beast", "cleric", "dragon", "elf", "goblin", "human", "knight",
        "merfolk", "soldier", "spirit", "vampire", "warrior", "wizard", "zombie",
    )),
    *(ProtectionQuality(QualityKind.CONDITION, name).fragment for name in CONDITIONS),
    ProtectionQuality.everything().fragment,
)

#: A keyword line of a Forge source script.
_KEYWORD_LINE = "K:"


def swap_protection_quality(
    script_text: str, rng: random.Random,
) -> tuple[str, str] | None:
    """Swap the quality of a protection keyword line (``K:Protection from red``)
    for another from :data:`PROTECTION_QUALITY_WHITELIST` (FR-058): the
    perturbed line and what changed, or None for any other line.

    The line's own quality is any :meth:`ProtectionQuality.parse` reads, a
    colour included; a quality it cannot read (a player, a filter no condition
    names) is left alone, like a selector outside the selector whitelist. The
    replacement is never the quality the line already names.
    """
    if not script_text.startswith(_KEYWORD_LINE):
        return None
    original = script_text[len(_KEYWORD_LINE):].strip()
    quality = ProtectionQuality.parse(original)
    if quality is None:
        return None
    alternatives = [
        fragment for fragment in PROTECTION_QUALITY_WHITELIST
        if ProtectionQuality.parse(fragment) != quality
    ]
    replacement = rng.choice(alternatives)
    return (
        f"{_KEYWORD_LINE}{replacement}",
        f"{PerturbationKind.SELECTOR}: {_KEYWORD_LINE}{original} -> {replacement}",
    )


def perturb_script(
    source_lines: list[str], rng: random.Random,
) -> tuple[list[str], str] | None:
    """Perturb the first script line that has something to perturb; None when
    no line does. A protection keyword line swaps its quality
    (:func:`swap_protection_quality`); any other line takes
    :func:`~effects.domain.altered_card_scripts.perturb`."""
    for index, line in enumerate(source_lines):
        swapped = swap_protection_quality(line, rng)
        if swapped is not None:
            lines = list(source_lines)
            lines[index] = swapped[0]
            return lines, swapped[1]
        result = perturb(line, rng)
        if result is None:
            continue
        perturbed, perturbation = result
        lines = list(source_lines)
        lines[index] = perturbed
        return lines, perturbation.describe()
    return None


def source_scripts(forge_cards_path: Path) -> list[Path]:
    """Every Forge source script under ``forge_cards_path``, in path order."""
    return sorted(Path(forge_cards_path).rglob("*.txt"))


@dataclass(frozen=True)
class BarredSources:
    """The cards no altered card is generated from: the ``held_out`` cards
    (folded names, ``DeckHoldout.exclusions``) and the ``excluded`` ones, which
    no sealed pool deals (``card_printings``)."""

    held_out: frozenset[str]
    excluded: ExcludedCards = ExcludedCards()

    def bars(self, card_name: str) -> bool:
        """Whether ``card_name``, as a script's ``Name:`` prints it, is held
        out or excluded."""
        return fold_card_name(card_name) in self.held_out or self.excluded.excludes(card_name)


def generate_altered_cards(
    forge_cards_path: Path,
    output_path: Path,
    barred: BarredSources,
    *,
    seed: int = RANDOM_SEED,
) -> list[GeneratedAlteredCard]:
    """Write one perturbed script of every eligible source script into the
    altered-card tree (FR-058a): single-faced, not held out, not an excluded
    card's (one no sealed pool deals, ``card_printings``, whose altered
    copies' records ``build-corpus`` drops), with a parameter the
    perturbations can change.

    No altered card is generated from a held-out card (FR-057): its changed text
    would not be held out, and generation is the only point where the rule
    can be enforced. ``barred.held_out`` is folded (``DeckHoldout.exclusions``)
    and a script's ``Name:`` is printed case, so it is folded here. The sources
    are :func:`source_scripts` of ``forge_cards_path``, a walk over all of
    Forge.

    An altered card is named by its perturbed script's digest (FR-058b), so a file
    already under its name is the same script: it is reused as it stands,
    never written over, because an earlier run's records join it by key.
    """
    sources = list(source_scripts(forge_cards_path))
    rng = random.Random(seed)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    rng.shuffle(sources)

    generated: list[GeneratedAlteredCard] = []
    names: set[str] = set()
    for source in sources:
        lines = _script_lines(source)
        card_name = None if lines is None else _eligible_card(lines, barred)
        if card_name is None:
            continue
        result = perturb_script(lines, rng)
        if result is None:
            continue
        perturbed, description = result
        if altered_card_name(card_name, altered_card_digest(perturbed)) in names:
            continue
        altered_card = write_altered_card(output_path, card_name, perturbed, description)
        names.add(altered_card.name)
        generated.append(altered_card)
    return generated


def _script_lines(source: Path) -> list[str] | None:
    """``source``'s lines; None where it cannot be read."""
    try:
        return source.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None


def _eligible_card(lines: list[str], barred: BarredSources) -> str | None:
    """The card a source script's ``lines`` name, where an altered card may
    be generated from it: named, not ``barred`` and single-faced."""
    card_name = script_card_name(lines)
    if card_name is None or barred.bars(card_name):
        return None
    return None if is_multi_face(lines) else card_name


class CollectorAbort(Exception):
    """A step found nothing to go on with and has logged why; the run exits
    with ``code``."""

    def __init__(self, code: int = 1) -> None:
        super().__init__(code)
        self.code = code


def run(config: CollectAlteredCardsConfig) -> int:
    """Generate altered cards, then play them through the records-only worker."""
    try:
        return _collect(config)
    except CollectorAbort as abort:
        return abort.code


def _collect(config: CollectAlteredCardsConfig) -> int:
    """:func:`run`'s steps, each raising :class:`CollectorAbort` once there
    is nothing left to play."""
    _check_directed_forks(config)
    if not config.forge_cards_path.is_dir():
        logger.error(
            "No Forge card scripts at %s. This command reads the *source* "
            "scripts, not the converted ones.", config.forge_cards_path,
        )
        raise CollectorAbort
    if config.round is AlteredCardRound.STEERED:
        from effects.application.steered_altered_cards import collect_steered

        return collect_steered(config, source_scripts(config.forge_cards_path))
    altered_cards = _generate(config)
    try:
        altered_cards = prepare_altered_cards(config, altered_cards)
        units = {altered_card.name: altered_card.games_unit() for altered_card in altered_cards}
        candidates = {
            altered_card.name: altered_card.deck_candidate() for altered_card in altered_cards
        }
        with collector_supervisor(
            config, altered_card_scripts=config.altered_card_scripts,
        ) as supervisor:
            counter = AlteredCardGameCounter(
                config.effect_records, supervisor.run_id, config.workers,
                continues=config.continues,
            )
            counter.seed(units)
            record_damaged_shards(supervisor, counter.damaged)
            supervisor.count_cut_games(counter.cut_games)
            play_altered_card_rounds(AlteredCardRounds(
                units=units, candidates=candidates, counter=counter, config=config,
            ), supervisor)
        return finish(config, units, counter, interrupted=supervisor.interrupted)
    finally:
        # The sidecar pass and every worker staged the tree into Forge's
        # custom-cards directory, which every later Forge startup reads.
        unstage_altered_cards()


def prepare_altered_cards(
    config: CollectAlteredCardsConfig, altered_cards: list[GeneratedAlteredCard],
) -> list[GeneratedAlteredCard]:
    """Every altered card's sidecar written before any deck holds it, then the ones
    Forge loaded and that print no held-out text."""
    _write_sidecars(config.altered_card_scripts)
    return _keep_unheld(config, _keep_loadable(altered_cards, config.altered_card_scripts))


def _check_directed_forks(config: CollectAlteredCardsConfig) -> None:
    """The startup check ``match-outcomes`` runs (FR-014): aborts naming the
    rule before any altered card is written when a listed rule cannot fork."""
    error = directed_fork_error(
        config.caps.directed_fork_rules, config.caps.directed_fork_probability,
    )
    if error is not None:
        logger.error("collect-altered-cards: %s", error)
        raise CollectorAbort


def _generate(
    config: CollectAlteredCardsConfig,
) -> list[GeneratedAlteredCard]:
    held_out = config.deck_holdout.exclusions()
    excluded = excluded_cards(config)
    altered_cards = generate_altered_cards(
        config.forge_cards_path, config.altered_card_scripts,
        BarredSources(held_out, excluded), seed=config.seed,
    )
    logger.info(
        "Generated %d altered-card scripts into %s (%d cards held out with their "
        "sources, %d no sealed pool deals left out)",
        len(altered_cards), config.altered_card_scripts, len(held_out), len(excluded),
    )
    for altered_card in altered_cards:
        logger.info("  %s, from %s: %s", altered_card.name, altered_card.source_card,
                    altered_card.perturbation)
    if not altered_cards:
        logger.error("No script had a perturbable parameter")
        raise CollectorAbort
    return altered_cards


def excluded_cards(config: CollectAlteredCardsConfig) -> ExcludedCards:
    """:meth:`CollectorConfig.excluded_cards`; aborts when the folder is
    missing or holds no edition file."""
    try:
        return config.excluded_cards()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        raise CollectorAbort from exc


def _write_sidecars(altered_card_scripts: Path) -> None:
    """Write every altered card's sidecar before the first game: an altered card without
    one produces records nothing can join. Aborts with the worker's code, or
    1 when it ran past its timeout and was killed."""
    # The sidecar pass is the run's first staging: claim it first, so another
    # command's first JVM leaves it alone while this run lasts.
    claim_staging()
    try:
        code = write_altered_card_sidecars(altered_card_scripts)
    except TimeoutError as exc:
        logger.error("%s; altered-card records would have no sidecar to join against", exc)
        raise CollectorAbort from exc
    if code != 0:
        logger.error(
            "AlteredCardSidecarMain exited %d; altered-card records would have no "
            "sidecar to join against", code,
        )
        raise CollectorAbort(code)


def _keep_loadable(
    altered_cards: list[GeneratedAlteredCard], altered_card_scripts: Path,
) -> list[GeneratedAlteredCard]:
    """The altered cards Forge loaded, per the sidecar pass's list, saying how many
    it rejected; aborts when it loaded none."""
    deckable = loadable_altered_cards(altered_cards, altered_card_scripts)
    rejected = len(altered_cards) - len(deckable)
    if rejected:
        logger.warning(
            "Forge rejected %d of %d perturbed scripts (%.1f%%); they are "
            "written and have sidecars but are not in its card database, so "
            "they are left out of the decks. A deck naming one is refused "
            "whole, not played as basics.",
            rejected, len(altered_cards), 100.0 * rejected / len(altered_cards),
        )
    if not deckable:
        logger.error(
            "Forge loaded none of the %d perturbed scripts, so there is "
            "nothing to deck.", len(altered_cards),
        )
        raise CollectorAbort
    return deckable


def drop_held_out_altered_cards(
    altered_cards: list[GeneratedAlteredCard], held_out: HeldOutCards,
) -> list[GeneratedAlteredCard]:
    """The altered cards whose sidecar prints no held-out text, deleting the
    fresh ones among the rest.

    Read off the sidecar, the only place the chained text exists. A dropped
    fresh altered card's files are deleted so a later round cannot stage them; a
    reused one is only left out of the decks, since an earlier run may have
    decked it and its records join its files (FR-058b). One with no sidecar
    is an error: the sidecar pass wrote every altered card's, so a missing one is
    an altered card nothing can check or join, and ``build-corpus`` could not tell
    that it prints a held-out text (``CollectorAbort``).
    """
    _require_sidecars(altered_cards)
    return [altered_card for altered_card in altered_cards if not _dropped(altered_card, held_out)]


def _require_sidecars(altered_cards: list[GeneratedAlteredCard]) -> None:
    from effects.infrastructure.sidecar_io import sidecar_path_for

    missing = [v.name for v in altered_cards if not sidecar_path_for(v.path).exists()]
    if missing:
        logger.error(
            "%d altered card(s) have no sidecar, so nothing can tell whether they "
            "print a held-out text, e.g. %s.", len(missing), ", ".join(missing[:5]),
        )
        raise CollectorAbort


def _dropped(altered_card: GeneratedAlteredCard, held_out: HeldOutCards) -> bool:
    """Whether the altered card's sidecar prints a held-out text, its files
    deleted when it is fresh."""
    from effects.infrastructure.sidecar_io import read_sidecar, sidecar_path_for

    sidecar_path = sidecar_path_for(altered_card.path)
    sidecar = read_sidecar(sidecar_path)
    if not any(
        line.script_text and held_out.holds_text(line.script_text)
        for line in sidecar.lines
    ):
        return False
    if altered_card.fresh:
        altered_card.path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)
    return True


def _keep_unheld(
    config: CollectAlteredCardsConfig, altered_cards: list[GeneratedAlteredCard],
) -> list[GeneratedAlteredCard]:
    """:func:`drop_held_out_altered_cards` under the holdout ``build-corpus``
    chooses; aborts when it drops every altered card."""
    trees = config.source_trees.converted()
    if trees.cards_folder is None or not trees.cards_folder.is_dir():
        logger.error(
            "No converted card tree among %s, so no altered card can be checked "
            "against the held-out texts, and one printing a held-out text would "
            "reach training games' boards.",
            ", ".join(str(folder) for folder in config.cards_folders),
        )
        raise CollectorAbort
    held_out = trees.holdout(config.holdout)
    kept = drop_held_out_altered_cards(altered_cards, held_out)
    if len(kept) < len(altered_cards):
        logger.info(
            "Dropped %d of %d altered card(s) printing a held-out text.",
            len(altered_cards) - len(kept), len(altered_cards),
        )
    if not kept:
        logger.error("Every altered card printed a held-out text; there is nothing to deck.")
        raise CollectorAbort
    return kept


def count_altered_card_shard(shard: Path) -> AlteredCardShardGames:
    """One shard's altered-card games: every record read once, a damaged shard's
    up to the damage, which it names, and a game without a game-end
    marker (cut; build-corpus drops it) left out."""
    from effects.infrastructure.shard_io import read_shard

    found = AlteredCardShardGames()
    read = read_records(read_shard(shard), found.add)
    found.damaged.extend(read.damaged)
    found.drop_games(read.cut)
    return found


class AlteredCardGameCounter(ShardLedger):
    """Each altered card's games from this run's own shards, and from those of the
    runs it continues, each read once.

    A shard is named ``{run_id}.{worker}-{lifetime}``, so another run writing
    to the same directory never counts here unless named in ``continues``; and
    a shard is final once its round's workers are stopped, so no later round
    reopens one. A cut game (no game-end marker) counts toward no altered card.
    """

    def __init__(
        self, records_dir: Path, run_id: str, workers: int | None,
        *, continues: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self._records_dir = Path(records_dir)
        self._prefix = f"{run_id}."
        self._continued = tuple(f"{earlier}." for earlier in continues)
        self._workers = workers
        #: Every record this run's own shards hold, over every round so far.
        self.records = 0
        #: Rounds counted so far.
        self.rounds = 0
        #: The directed forks of every shard counted so far, each once.
        self.directed = DirectedForkGames()

    def fresh_shards(self) -> list[Path]:
        """This run's shards not yet counted."""
        return self.fresh(self._records_dir, (self._prefix,))

    def _count(self, shards: list[Path]) -> AlteredCardShardGames:
        found = AlteredCardShardGames()
        self.count(shards, ShardPass(
            count_altered_card_shard, self._workers, PROGRESS_EVERY_SHARDS,
        ), found.merge)
        self.directed.merge(found.directed)
        for message in found.damaged:
            logger.warning("%s; its records before the damage are counted, and the "
                           "shard is not read again", message)
        return found

    def seed(self, units: Mapping[str, AlteredCardGames]) -> None:
        """Credit the games of the continued runs' shards to ``units``, before
        the first round; their records are no record of this run's."""
        if not self._continued:
            return
        shards = self.fresh(self._records_dir, self._continued)
        credit_games(units, self._count(shards))
        logger.info(
            "Counted %d shard(s) of the continued run(s); %d of %d altered cards "
            "already have their games", len(shards),
            sum(1 for unit in units.values() if unit.progress), len(units),
        )

    def update(self, units: Mapping[str, AlteredCardGames]) -> set[str]:
        """Credit the new shards' games to ``units``; the names of the units
        their snapshots showed."""
        found = self._count(self.fresh_shards())
        self.records += found.records
        self.rounds += 1
        return credit_games(units, found)


@dataclass(frozen=True)
class DeckDraw:
    """What a round's decks are drawn from: the deck candidates, how many
    decks, and the stream that draws them."""

    candidates: Mapping[str, DeckCandidate]
    count: int
    rng: random.Random


def decks_of(
    weights: dict[str, float], units: Mapping[str, AlteredCardGames], draw: DeckDraw, *,
    by_rule: bool,
) -> RoundDecks:
    """A round's decks, and in the steered round the rule each deck is aimed
    at: a steered deck holds one rule's altered cards (FR-058d), decks dealt to the
    rules by the games their altered cards lack."""
    if not by_rule:
        return RoundDecks(build_coverage_decks(
            weights, draw.candidates, draw.count, rng=draw.rng,
        ))
    per_rule: dict[str, dict[str, float]] = {}
    for name, weight in weights.items():
        per_rule.setdefault(units[name].rule or "", {})[name] = weight
    return _rule_decks(per_rule, draw)


def _rule_decks(per_rule: dict[str, dict[str, float]], draw: DeckDraw) -> RoundDecks:
    """``draw.count`` rules drawn by their altered cards' summed weights, one deck
    of each drawn rule's altered cards; a rule that yields no deck is skipped."""
    rules = sorted(per_rule)
    drawn = draw.rng.choices(
        rules, weights=[sum(per_rule[r].values()) for r in rules], k=draw.count,
    )
    decks: list[list[str]] = []
    aimed: list[str | None] = []
    for rule in drawn:
        deck = build_coverage_decks(per_rule[rule], draw.candidates, 1, rng=draw.rng)
        if deck:
            decks.append(deck[0])
            aimed.append(rule)
    return RoundDecks(decks, aimed)


@dataclass
class AlteredCardRounds:
    """The altered-card rounds' units for the round loop: every altered card a unit,
    weighted by the games it lacks, its games counted from this run's own
    shards. An altered card a round's games showed and that gained no game counts
    a stalled round, and retires after ``--no-progress-rounds`` of them in a
    row; one written into decks no game showed retires after
    ``UNSEEN_RETIRE_FACTOR`` times as many. ``by_rule``: the steered round's
    decks, one rule's altered cards each."""

    units: dict[str, AlteredCardGames]
    candidates: Mapping[str, DeckCandidate]
    counter: AlteredCardGameCounter
    config: CollectAlteredCardsConfig
    by_rule: bool = False
    #: The listed rules' directed-fork probabilities, set before the first
    #: round and after every round.
    steering: DirectedSteering = field(init=False)
    label: ClassVar[str] = "altered-card"
    no_decks: ClassVar[str] = "No unfinished altered card has a deck candidate; nothing to deck."
    stopping: ClassVar[str] = "Interrupted after round %d; stopping instead of starting another"

    def __post_init__(self) -> None:
        self.steering = DirectedSteering.of(self.config)

    @property
    def target(self) -> int:
        return self.config.altered_card_games

    @property
    def awaited(self) -> dict[str, AlteredCardGames]:
        return self.units

    def before_rounds(self, supervisor: CollectorSupervisor) -> None:
        self.steering.steer(supervisor, self.counter.directed)

    def weights(self) -> dict[str, float]:
        return missing_games(self.units, self.target)

    def decks(self, weights: dict[str, float], plan: RoundPlan) -> RoundDecks:
        draw = DeckDraw(self.candidates, plan.decks_per_round, plan.rng)
        return decks_of(weights, self.units, draw, by_rule=self.by_rule)

    def count_round(self, round_number: int) -> set[str]:
        """Credit the round's shards; the altered cards their games showed."""
        return self.counter.update(self.units)

    def after_count(self, supervisor: CollectorSupervisor) -> None:
        self.steering.steer(supervisor, self.counter.directed)

    def charged(self, cards: set[str], shown: set[str]) -> RoundCharge:
        written = cards & set(self.units)
        return RoundCharge(written & shown, written)

    def summary(self, round_number: int, retired: list[str]) -> str:
        return round_line(round_number, self.units, self.target, len(retired))


def play_altered_card_rounds(
    rounds: AlteredCardRounds, supervisor: CollectorSupervisor, *,
    rng: random.Random | None = None,
) -> bool:
    """Play rounds until every altered card has ``--altered-card-games`` games or has
    retired (FR-058a); True when Ctrl-C ended them. Each round plays
    ``--decks-per-round`` matches; the decks are drawn from ``rng``, by
    default one seeded with ``--seed``."""
    config = rounds.config
    plan = RoundPlan(
        config.decks_per_round, config.no_progress_rounds,
        rng if rng is not None else random.Random(config.seed),
    )
    return play_rounds(rounds, supervisor, plan).interrupted


def round_line(round_number: int, units: Mapping[str, AlteredCardGames], target: int,
               retired: int) -> str:
    done = sum(1 for unit in units.values() if unit.satisfied(target))
    remaining = sum(1 for unit in units.values() if not unit.done(target))
    return (
        f"altered-card round {round_number}: {done} with {target} games, "
        f"{remaining} remaining, {retired} retired this round"
    )


def finish(
    config: CollectAlteredCardsConfig, units: Mapping[str, AlteredCardGames],
    counter: AlteredCardGameCounter, *, interrupted: bool,
) -> int:
    """Report what the run's rounds collected; 130 when Ctrl-C ended them, 1
    when they played and wrote no record at all."""
    played = sum(1 for unit in units.values() if unit.progress)
    retired = sum(1 for unit in units.values() if unit.retired)
    if interrupted:
        logger.warning(
            "Interrupted after %d new effect records; the altered-card round did not finish",
            counter.records,
        )
        return 130
    if counter.rounds == 0:
        if is_complete(units, config.altered_card_games):
            logger.info(
                "Every one of %d altered cards already has its %d games or has retired; "
                "no round to play", len(units), config.altered_card_games,
            )
            return 0
        logger.error(
            "No round was played and %d altered card(s) still short of %d games: "
            "none of them could be decked.",
            sum(1 for unit in units.values() if not unit.done(config.altered_card_games)),
            config.altered_card_games,
        )
        return 1
    if counter.records <= 0:
        logger.error(
            "The altered-card round played its matches and added no new effect "
            "records at all. The staged scripts most likely never reached "
            "Forge's card database under the names the decks file spells, so "
            "every deck materialized as basics only.",
        )
        return 1
    logger.info(
        "Collected %d new effect records; %d of %d altered cards played in at least "
        "one game, %d retired short of %d games",
        counter.records, played, len(units), retired, config.altered_card_games,
    )
    return 0
