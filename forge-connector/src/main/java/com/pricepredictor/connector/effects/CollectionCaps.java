package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.NumericProperties;
import com.pricepredictor.connector.NumericProperties.DoubleSetting;
import com.pricepredictor.connector.NumericProperties.IntSetting;
import com.pricepredictor.connector.WorkerProperties;
import com.pricepredictor.connector.WorkerProperties.OnMalformed;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * The caps and budgets every collecting supervisor shares (023 FR-028).
 *
 * @param playabilityRate stage 1 of decision sampling (FR-033b): the share of
 *                enumerated decision candidates evaluated
 * @param zoneCandidateRate the share of zone-bucket candidates written, both
 *                stages together ({@link DecisionSample#ZONE})
 * @param plainCandidateRate the share of plain-bucket candidates written,
 *                both stages together ({@link DecisionSample#PLAIN})
 * @param aimedAt the rules a {@code collect-coverage} or {@code
 *                collect-altered-cards} run aims at (FR-009a), stamped on every
 *                record it writes as {@code aimed_at}, possibly empty; absent
 *                on a {@code match-outcomes} run, whose records carry none
 * @param countDroppedEvents whether each game's events that reached no record
 *                are written beside the shard for the supervisor to sum
 *                (FR-041, {@link DroppedEvents})
 * @param directedForkRules the rules directed forks are taken for, in the
 *                order that breaks a tie between two rules of one probability
 *                (FR-010a); empty takes none
 * @param directedForksPerGame the directed forks one game may take, kept or
 *                discarded, beside the other fork budgets (FR-012)
 * @param directedForkProbability the chance a boundary where an enabled
 *                rule's precondition holds forks, for a rule with no
 *                probability of its own, in (0, 1]; the supervisor refuses
 *                any other value before a worker starts (FR-014)
 * @param directedRuleProbabilities a listed rule's own probability, in
 *                [0, 1], by rule id, from {@code
 *                effect.directed.probability.<rule>}; a rule at 0 never forks
 * @param maxRecordsPerGame the records one game may write, its forks'
 *                included; the shard writer withholds the rest and names the
 *                game (FR-041a, {@link RecordShardWriter})
 */
public record CollectionCaps(
        int manaCap,
        double playabilityRate,
        double zoneCandidateRate,
        double plainCandidateRate,
        int interventionsPerGame,
        int probesPerGame,
        List<String> probeKeywords,
        double randomPlayerShare,
        double randomPlayerProbability,
        Optional<List<String>> aimedAt,
        boolean countDroppedEvents,
        List<String> directedForkRules,
        int directedForksPerGame,
        double directedForkProbability,
        Map<String, Double> directedRuleProbabilities,
        int maxRecordsPerGame) {

    /**
     * {@code --probe-keywords}'s default: every damage-step keyword gate 2
     * checks, in the corpus's spelling and the order of its table
     * ({@code effects.domain.damage_step_keywords}), which the probe rotation
     * reads. A worker started without the property probes all eight, as a
     * supervisor's default run does; the property set blank probes none.
     */
    public static final List<String> DEFAULT_PROBE_KEYWORDS = List.of(
            "first_strike", "double_strike", "deathtouch", "lifelink",
            "trample", "indestructible", "wither", "infect");

    /** {@code --max-records-per-game}'s default (FR-041a). */
    public static final int DEFAULT_MAX_RECORDS_PER_GAME = 5000;

    public CollectionCaps {
        probeKeywords = List.copyOf(probeKeywords);
        directedForkRules = List.copyOf(directedForkRules);
        directedRuleProbabilities = Map.copyOf(directedRuleProbabilities);
    }

    public static CollectionCaps defaults() {
        return new CollectionCaps(
                1, 0.01, 0.0001, 0.001, 2, 2, DEFAULT_PROBE_KEYWORDS, 0.0, 0.0, Optional.empty(), false,
                List.of(), 2, 0.25, Map.of(), DEFAULT_MAX_RECORDS_PER_GAME);
    }

    public static final String MANA_CAP = "effect.mana.cap";
    public static final String PLAYABILITY_RATE = "effect.playability.rate";
    public static final String ZONE_CANDIDATE_RATE = "effect.zone.candidate.rate";
    public static final String PLAIN_CANDIDATE_RATE = "effect.plain.candidate.rate";
    public static final String INTERVENTIONS_PER_GAME = "effect.interventions.per.game";
    public static final String PROBES_PER_GAME = "effect.probes.per.game";
    public static final String PROBE_KEYWORDS = "effect.probe.keywords";
    public static final String RANDOM_PLAYER_SHARE = "effect.random.player.share";
    public static final String RANDOM_PLAYER_PROBABILITY = "effect.random.player.probability";
    public static final String AIMED_AT = "effect.aimed.at";
    public static final String COUNT_DROPPED_EVENTS = "effect.count.dropped.events";
    public static final String DIRECTED_FORK_RULES = "effect.directed.fork.rules";
    public static final String DIRECTED_FORKS_PER_GAME = "effect.directed.forks.per.game";
    public static final String DIRECTED_FORK_PROBABILITY = "effect.directed.fork.probability";
    /** A listed rule's own probability: this prefix and the rule id, {@code effect.directed.probability.704.5f}. */
    public static final String DIRECTED_RULE_PROBABILITY = "effect.directed.probability.";
    public static final String MAX_RECORDS_PER_GAME = "effect.max.records.per.game";

    /**
     * Read from the {@code effect.*} system properties the supervisor sets.
     *
     * <p>Each falls back to its default rather than failing, because a
     * worker started without instrumentation sets none of them and one
     * started by an older supervisor may set only some. A malformed value
     * keeps the default too, and says so once on stderr. The exception is a
     * listed rule's own probability: a run sets it only to steer what the
     * rule collects, so a malformed one is refused ({@link
     * #directedRuleProbabilities}).
     */
    public static CollectionCaps fromSystemProperties() {
        CollectionCaps defaults = defaults();
        OnMalformed policy = OnMalformed.WARN_AND_DEFAULT;
        // The directed forks (FR-012). Unset, as on a worker an older
        // supervisor started, no rule is named and none is taken.
        List<String> directedRules = WorkerProperties.listProperty(DIRECTED_FORK_RULES);
        return new CollectionCaps(
                NumericProperties.intProperty(
                        IntSetting.of(MANA_CAP,
                                defaults.manaCap()), policy),
                NumericProperties.doubleProperty(
                        new DoubleSetting(PLAYABILITY_RATE,
                                defaults.playabilityRate()), policy),
                NumericProperties.doubleProperty(
                        new DoubleSetting(ZONE_CANDIDATE_RATE,
                                defaults.zoneCandidateRate()), policy),
                NumericProperties.doubleProperty(
                        new DoubleSetting(PLAIN_CANDIDATE_RATE,
                                defaults.plainCandidateRate()), policy),
                NumericProperties.intProperty(
                        IntSetting.of(INTERVENTIONS_PER_GAME,
                                defaults.interventionsPerGame()), policy),
                NumericProperties.intProperty(
                        IntSetting.of(PROBES_PER_GAME,
                                defaults.probesPerGame()), policy),
                // Unset, the default eight; set blank, as a run emptying
                // --probe-keywords sends it, none.
                WorkerProperties.presentListProperty(PROBE_KEYWORDS)
                        .orElse(defaults.probeKeywords()),
                // The random player's two knobs (024 FR-021). A share of matches
                // and a per-decision P: both are drawn in the JVM, so the
                // supervisor can only name them. The Python side refuses a
                // share without a P before any worker starts (024 FR-026); a
                // worker reads what it is given and defaults the rest.
                NumericProperties.doubleProperty(
                        new DoubleSetting(RANDOM_PLAYER_SHARE,
                                defaults.randomPlayerShare()), policy),
                NumericProperties.doubleProperty(
                        new DoubleSetting(RANDOM_PLAYER_PROBABILITY,
                                defaults.randomPlayerProbability()), policy),
                // Present, even blank, on every coverage and altered-card run and
                // on no other: its presence is what marks the run's records
                // aimed (FR-009a), its value the rules they were aimed at.
                WorkerProperties.presentListProperty(AIMED_AT),
                WorkerProperties.flag(COUNT_DROPPED_EVENTS),
                directedRules,
                NumericProperties.intProperty(
                        IntSetting.of(DIRECTED_FORKS_PER_GAME,
                                defaults.directedForksPerGame()), policy),
                NumericProperties.doubleProperty(
                        new DoubleSetting(DIRECTED_FORK_PROBABILITY,
                                defaults.directedForkProbability()), policy),
                directedRuleProbabilities(directedRules),
                // A game whose AIs loop (Chain of Smog's copies, a free
                // ability re-activated forever) is cut off at the cap.
                NumericProperties.intProperty(
                        IntSetting.of(MAX_RECORDS_PER_GAME,
                                defaults.maxRecordsPerGame()), policy));
    }

    /**
     * Each listed rule's own probability, read from {@code
     * effect.directed.probability.<rule>}; a rule without the property is
     * left out and takes {@code --directed-fork-probability}. A value outside
     * [0, 1], or one that is not a number, ends the worker with {@code
     * BAD_CONFIG} naming the property. A property naming a rule the run does
     * not list is not read.
     */
    static Map<String, Double> directedRuleProbabilities(List<String> rules) {
        Map<String, Double> probabilities = new HashMap<>();
        for (String rule : rules) {
            NumericProperties.probability(DIRECTED_RULE_PROBABILITY + rule)
                    .ifPresent(probability -> probabilities.put(rule, probability));
        }
        return probabilities;
    }

    /** The probability {@code rule} forks with at a boundary its precondition holds at. */
    public double directedForkProbability(String rule) {
        return directedRuleProbabilities.getOrDefault(rule, directedForkProbability);
    }

    /**
     * Whether any directed fork may be taken: a rule is named and the budget
     * allows one.
     */
    public boolean directedForksEnabled() {
        return !directedForkRules.isEmpty() && directedForksPerGame > 0;
    }

    /** Whether any match of this run may have a random player at all. */
    public boolean randomPlayerEnabled() {
        return randomPlayerShare > 0.0;
    }

    /**
     * Whether any probe fork should be taken at all.
     *
     * <p>With no keywords named, none is — whatever the build state. The
     * flag is the runtime switch, separate from the build decision gate 2
     * drives.
     */
    public boolean probesEnabled() {
        return !probeKeywords.isEmpty();
    }
}
