package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.StdStreams;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The caps a collecting worker runs under, and how they reach it from the
 * supervisor.
 */
class CollectionCapsTest {

    @Test
    void theDefaultCapsAreTheContracts() {
        CollectionCaps defaults = CollectionCaps.defaults();
        // One record per mana ability per game: this collector is built per
        // game, and a Mountain's dozen taps observe a board that barely moved.
        assertEquals(1, defaults.manaCap());
        // Two-stage decision sampling (FR-033b): one candidate in a hundred
        // evaluated, one in ten thousand failing only zone written, one in a
        // thousand plain candidates.
        assertEquals(List.of(0.01, 0.0001, 0.001), samplingRates(defaults));
        // Two interventions and two probes a game.
        assertEquals(List.of(2, 2), forksPerGame(defaults));
        // A worker started without the property probes what a supervisor's
        // default run sends: all eight damage-step keywords, in gate 2's order.
        assertEquals(List.of("first_strike", "double_strike", "deathtouch", "lifelink",
                "trample", "indestructible", "wither", "infect"), defaults.probeKeywords());
        assertTrue(defaults.probesEnabled());
        // FR-041a: a game writes at most 5000 records.
        assertEquals(5000, defaults.maxRecordsPerGame());
    }

    /**
     * The caps arrive as system properties the supervisor sets.
     *
     * <p>Every one is a per-worker-process quantity the Python side cannot
     * observe, so the flags are inert unless this reads them — which is exactly
     * the state they were in before: parsed by the CLI and never sent.
     */
    @Test
    void capsAreReadFromSystemProperties() {
        Map<String, String> properties = Map.of(
                "effect.mana.cap", "7",
                "effect.playability.rate", "0.5",
                "effect.zone.candidate.rate", "0.125",
                "effect.plain.candidate.rate", "0.25",
                "effect.interventions.per.game", "3",
                "effect.probes.per.game", "4",
                "effect.probe.keywords", "wither, infect",
                "effect.max.records.per.game", "12");
        properties.forEach(System::setProperty);
        try {
            assertEquals(TestCaps.caps()
                            .manaCap(7)
                            .playabilityRate(0.5)
                            .candidateRates(new TestCaps.CandidateRates(0.125, 0.25))
                            .interventions(3)
                            .probes(4)
                            .probeKeywords("wither", "infect")
                            .maxRecordsPerGame(12)
                            .build(),
                    CollectionCaps.fromSystemProperties());
        } finally {
            properties.keySet().forEach(System::clearProperty);
        }
    }

    /**
     * The probe keywords are read by the property's presence: unset, the
     * default eight; set blank, which is what a run emptying {@code
     * --probe-keywords} sends, none at all.
     */
    @Test
    void aBlankProbeKeywordPropertyProbesNothingAndAnUnsetOneTheDefaults() {
        assertEquals(CollectionCaps.DEFAULT_PROBE_KEYWORDS,
                CollectionCaps.fromSystemProperties().probeKeywords());
        System.setProperty(CollectionCaps.PROBE_KEYWORDS, "");
        try {
            CollectionCaps caps = CollectionCaps.fromSystemProperties();
            assertEquals(List.of(), caps.probeKeywords());
            assertFalse(caps.probesEnabled());
        } finally {
            System.clearProperty(CollectionCaps.PROBE_KEYWORDS);
        }
    }

    @Test
    void anUnsetPropertyKeepsItsDefault() {
        // A worker started without instrumentation sets none of them, and one
        // started by an older supervisor may set only some.
        CollectionCaps caps = CollectionCaps.fromSystemProperties();
        assertEquals(CollectionCaps.defaults(), caps);
    }

    @Test
    void aMalformedPropertyKeepsItsDefaultRatherThanFailing() throws Throwable {
        System.setProperty(CollectionCaps.MANA_CAP, "not-a-number");
        String warning;
        try {
            warning = StdStreams.captureStderr(() -> assertEquals(
                    CollectionCaps.defaults().manaCap(),
                    CollectionCaps.fromSystemProperties().manaCap())).strip();
        } finally {
            System.clearProperty(CollectionCaps.MANA_CAP);
        }
        assertEquals(1, warning.lines().count(), warning);
        assertTrue(warning.contains(CollectionCaps.MANA_CAP) && warning.contains("not-a-number"),
                warning);
    }

    /** The two knobs of the random player travel like every other cap. */
    @Test
    void theRandomPlayerKnobsAreReadFromSystemProperties() {
        System.setProperty("effect.random.player.share", "0.125");
        System.setProperty("effect.random.player.probability", "0.3");
        try {
            CollectionCaps caps = CollectionCaps.fromSystemProperties();
            assertEquals(0.125, caps.randomPlayerShare());
            assertEquals(0.3, caps.randomPlayerProbability());
            assertTrue(caps.randomPlayerEnabled());
        } finally {
            System.clearProperty("effect.random.player.share");
            System.clearProperty("effect.random.player.probability");
        }
        assertEquals(0.0, CollectionCaps.defaults().randomPlayerShare());
        assertFalse(CollectionCaps.defaults().randomPlayerEnabled());
    }

    /**
     * {@code effect.aimed.at} is read by its presence (FR-009a): unset, the run
     * aims at nothing; set blank, at no rule in particular, which a coverage
     * run with no {@code --directed-fork-rules} is; set, at its rules.
     */
    @Test
    void theAimedAtRulesAreReadByThePropertysPresence() {
        assertEquals(Optional.empty(), CollectionCaps.fromSystemProperties().aimedAt());
        try {
            System.setProperty(CollectionCaps.AIMED_AT, "");
            assertEquals(Optional.of(List.of()), CollectionCaps.fromSystemProperties().aimedAt());
            System.setProperty(CollectionCaps.AIMED_AT, "704.5f, 702.19b");
            assertEquals(Optional.of(List.of("704.5f", "702.19b")),
                    CollectionCaps.fromSystemProperties().aimedAt());
        } finally {
            System.clearProperty(CollectionCaps.AIMED_AT);
        }
        assertEquals(Optional.empty(), CollectionCaps.defaults().aimedAt());
    }

    /**
     * {@code effect.count.dropped.events} (FR-041): off unless the supervisor
     * passes {@code --count-dropped-events}, which sends it {@code true}.
     */
    @Test
    void theDroppedEventCountIsOffUnlessThePropertySaysTrue() {
        assertFalse(CollectionCaps.defaults().countDroppedEvents());
        assertFalse(CollectionCaps.fromSystemProperties().countDroppedEvents());
        try {
            System.setProperty(CollectionCaps.COUNT_DROPPED_EVENTS, "true");
            assertTrue(CollectionCaps.fromSystemProperties().countDroppedEvents());
            System.setProperty(CollectionCaps.COUNT_DROPPED_EVENTS, "false");
            assertFalse(CollectionCaps.fromSystemProperties().countDroppedEvents());
        } finally {
            System.clearProperty(CollectionCaps.COUNT_DROPPED_EVENTS);
        }
    }

    /**
     * The directed forks (FR-012): no rule named unless the supervisor names
     * one, two a game and a quarter of matching boundaries by default, and
     * all three read from their properties.
     */
    @Test
    void theDirectedForkCapsAreReadFromSystemProperties() {
        CollectionCaps defaults = CollectionCaps.defaults();
        assertEquals(List.of(List.of(), 2, 0.25), directedForks(defaults));
        assertFalse(defaults.directedForksEnabled());
        assertEquals(defaults, CollectionCaps.fromSystemProperties());
        Map<String, String> properties = Map.of(
                CollectionCaps.DIRECTED_FORK_RULES, "704.5f, 702.19b",
                CollectionCaps.DIRECTED_FORKS_PER_GAME, "3",
                CollectionCaps.DIRECTED_FORK_PROBABILITY, "1.0");
        properties.forEach(System::setProperty);
        try {
            CollectionCaps caps = CollectionCaps.fromSystemProperties();
            assertEquals(List.of(List.of("704.5f", "702.19b"), 3, 1.0), directedForks(caps));
            assertTrue(caps.directedForksEnabled());
        } finally {
            properties.keySet().forEach(System::clearProperty);
        }
    }

    /** A blank rule list, which is what a run naming no rule sends, takes no directed fork. */
    @Test
    void aBlankRuleListTakesNoDirectedFork() {
        System.setProperty(CollectionCaps.DIRECTED_FORK_RULES, "");
        try {
            assertFalse(CollectionCaps.fromSystemProperties().directedForksEnabled());
        } finally {
            System.clearProperty(CollectionCaps.DIRECTED_FORK_RULES);
        }
        assertFalse(TestCaps.caps().directed(0, 1.0, "704.5f").build().directedForksEnabled(),
                "nor does a budget of none");
    }

    /**
     * A game's counts are appended as one {@code event_type, phase, count}
     * line each, so a lifetime's file is the concatenation of its games and
     * the supervisor sums the lines.
     */
    @Test
    void aGamesDroppedEventsAppendOneTabSeparatedLinePerTypeAndPhase(@TempDir Path dir)
            throws Exception {
        Path file = dir.resolve("run.0-l1" + DroppedEvents.SUFFIX);
        DroppedEvents first = new DroppedEvents();
        first.count(EventType.ZONE_CHANGE, "upkeep");
        first.count(EventType.ZONE_CHANGE, "upkeep");
        first.count(EventType.MANA_PRODUCED, "main1");
        first.appendTo(file);
        DroppedEvents second = new DroppedEvents();
        second.count(EventType.ZONE_CHANGE, "upkeep");
        second.appendTo(file);
        // A game that dropped nothing appends nothing.
        new DroppedEvents().appendTo(file);

        assertEquals(List.of(
                        "zone_change\tupkeep\t2", "mana_produced\tmain1\t1",
                        "zone_change\tupkeep\t1"),
                Files.readAllLines(file));
    }

    /** Before a game has a phase, an event is counted under {@code none}. */
    @Test
    void anEventBeforeAnyPhaseIsCountedUnderNone() {
        assertEquals(DroppedEvents.NO_PHASE, DroppedEvents.phaseOf(null));
        assertEquals("none", DroppedEvents.NO_PHASE);
    }

    /** The decision-sampling rates: playability, zone candidates, plain candidates. */
    private static List<Double> samplingRates(CollectionCaps caps) {
        return List.of(caps.playabilityRate(), caps.zoneCandidateRate(), caps.plainCandidateRate());
    }

    /** The interventions and the probes a game may take. */
    private static List<Integer> forksPerGame(CollectionCaps caps) {
        return List.of(caps.interventionsPerGame(), caps.probesPerGame());
    }

    /** The directed forks' rules, their number a game and their probability. */
    private static List<Object> directedForks(CollectionCaps caps) {
        return List.of(caps.directedForkRules(), caps.directedForksPerGame(),
                caps.directedForkProbability());
    }
}
