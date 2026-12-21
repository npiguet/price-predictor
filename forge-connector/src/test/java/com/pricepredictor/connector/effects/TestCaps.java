package com.pricepredictor.connector.effects;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * A {@link CollectionCaps} for a test: the defaults, with only what the test
 * varies named. A positional constructor call leaves the reader counting
 * arguments to learn that {@code 2, 0} means two interventions and no probes.
 */
public final class TestCaps {

    private int manaCap;
    private double playabilityRate;
    private double zoneCandidateRate;
    private double plainCandidateRate;
    private int interventions;
    private int probes;
    private List<String> probeKeywords;
    private double randomPlayerShare;
    private double randomPlayerProbability;
    private Optional<List<String>> aimedAt;
    private boolean countDroppedEvents;
    private List<String> directedForkRules;
    private int directedForksPerGame;
    private double directedForkProbability;
    private Map<String, Double> directedRuleProbabilities;
    private int maxRecordsPerGame;

    private TestCaps(CollectionCaps from) {
        manaCap = from.manaCap();
        playabilityRate = from.playabilityRate();
        zoneCandidateRate = from.zoneCandidateRate();
        plainCandidateRate = from.plainCandidateRate();
        interventions = from.interventionsPerGame();
        probes = from.probesPerGame();
        probeKeywords = from.probeKeywords();
        randomPlayerShare = from.randomPlayerShare();
        randomPlayerProbability = from.randomPlayerProbability();
        aimedAt = from.aimedAt();
        countDroppedEvents = from.countDroppedEvents();
        directedForkRules = from.directedForkRules();
        directedForksPerGame = from.directedForksPerGame();
        directedForkProbability = from.directedForkProbability();
        directedRuleProbabilities = new HashMap<>(from.directedRuleProbabilities());
        maxRecordsPerGame = from.maxRecordsPerGame();
    }

    /**
     * {@link CollectionCaps#defaults()} without its probe keywords, to be
     * varied: a test takes a probe fork only for the keywords it names, so a
     * combat in a test about something else forks nothing.
     */
    public static TestCaps caps() {
        TestCaps caps = new TestCaps(CollectionCaps.defaults());
        caps.probeKeywords = List.of();
        return caps;
    }

    /** {@link #caps()} unvaried: the defaults taking no probe fork. */
    public static CollectionCaps unprobed() {
        return caps().build();
    }

    public TestCaps manaCap(int cap) {
        manaCap = cap;
        return this;
    }

    public TestCaps playabilityRate(double rate) {
        playabilityRate = rate;
        return this;
    }

    /** The shares of zone and plain candidates written, both stages together (FR-033b). */
    public record CandidateRates(double zone, double plain) {
    }

    public TestCaps candidateRates(CandidateRates rates) {
        zoneCandidateRate = rates.zone();
        plainCandidateRate = rates.plain();
        return this;
    }

    /** Every decision candidate evaluated and written: both sampling stages keep all. */
    public TestCaps everyDecision() {
        return playabilityRate(1.0).candidateRates(new CandidateRates(1.0, 1.0));
    }

    public TestCaps interventions(int perGame) {
        interventions = perGame;
        return this;
    }

    public TestCaps probes(int perGame) {
        probes = perGame;
        return this;
    }

    public TestCaps probeKeywords(String... keywords) {
        probeKeywords = List.of(keywords);
        return this;
    }

    /** The share of matches with a random player, and the probability of a random choice there. */
    public record RandomPlayer(double share, double probability) {
    }

    public TestCaps randomPlayer(RandomPlayer randomPlayer) {
        randomPlayerShare = randomPlayer.share();
        randomPlayerProbability = randomPlayer.probability();
        return this;
    }

    /** A coverage or altered-card run aimed at {@code rules}, possibly none. */
    public TestCaps aimedAt(String... rules) {
        aimedAt = Optional.of(List.of(rules));
        return this;
    }

    /** A run that writes each game's dropped-event counts beside its shard (FR-041). */
    public TestCaps countDroppedEvents() {
        countDroppedEvents = true;
        return this;
    }

    /**
     * Directed forks for {@code rules}, in tie-break order, at most
     * {@code perGame} a game, a matching boundary forking with
     * {@code probability} (FR-010a, FR-012).
     */
    public TestCaps directed(int perGame, double probability, String... rules) {
        directedForkRules = List.of(rules);
        directedForksPerGame = perGame;
        directedForkProbability = probability;
        return this;
    }

    /** {@code rule}'s own probability, beside the run's (D8). */
    public record RuleProbability(String rule, double probability) {
    }

    public TestCaps directedProbability(RuleProbability own) {
        directedRuleProbabilities.put(own.rule(), own.probability());
        return this;
    }

    /** At most {@code max} records a game (FR-041a). */
    public TestCaps maxRecordsPerGame(int max) {
        maxRecordsPerGame = max;
        return this;
    }

    public CollectionCaps build() {
        return new CollectionCaps(manaCap, playabilityRate, zoneCandidateRate,
                plainCandidateRate, interventions, probes,
                probeKeywords, randomPlayerShare, randomPlayerProbability, aimedAt,
                countDroppedEvents, directedForkRules, directedForksPerGame,
                directedForkProbability, directedRuleProbabilities, maxRecordsPerGame);
    }
}
