package com.pricepredictor.connector;

import forge.util.MyRandom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;

/**
 * In-memory index of a pod table for draft game evaluation.
 *
 * <p>File format: one drafter entry per line,
 * {@code draft_id;set_code;label;kind;Card1|Card2|...}. {@code kind} is
 * {@code deck} when the cards are a finished deck to play as given, or
 * {@code pool} when they are a drafter's draft pool, from which Forge's own
 * drafted-pool builder ({@code BoosterDeckBuilder}) produces the deck.
 *
 * <p>Drafter entries are grouped by {@code draft_id} into pods. A pairing is two
 * distinct drafters of one pod, so pool and set quality are held constant within
 * every comparison. Mirror pairs — both drafters carrying the same label — are
 * rejected unless the caller asks for them.
 *
 * <p>Written once by {@code python -m draft play-draft-games}; this class is the
 * pod-table counterpart of {@link GeneratedDecksIndex}.
 */
public class PodTableIndex {

    /**
     * How a drafter entry's cards are to be read, as the pod table spells it.
     *
     * <p>The table's writer, {@code draft.infrastructure.draft_game_worker}, holds the other
     * half of this vocabulary, so a spelling is changed on both sides or
     * neither. A kind outside it is refused rather than read as a deck: a
     * misspelt {@code pool} played as given would put an unbuilt pool in the
     * tally under the drafter's label.
     */
    public enum DrafterEntryKind implements WireNamed {
        /** A finished deck, played as given. */
        DECK("deck"),
        /** A draft pool in pick order, built into a deck before play. */
        POOL("pool");

        private final String wireName;

        DrafterEntryKind(String wireName) {
            this.wireName = wireName;
        }

        /** The {@code kind} field a drafter entry's line carries. */
        @Override
        public String wireName() {
            return wireName;
        }
    }

    /**
     * One parsed pod table line: one drafter's deck or draft pool.
     *
     * @param draftId   Pod identifier; compared only for equality
     * @param setCode   MTG set code the pod drafted
     * @param label     Agent label; becomes {@code method_A} / {@code method_B}
     * @param kind      How {@code cardNames} is to be read
     * @param cardNames A finished deck, or a draft pool
     */
    public record DrafterEntry(
            String draftId,
            String setCode,
            String label,
            DrafterEntryKind kind,
            List<String> cardNames) {

        public boolean isPool() {
            return kind == DrafterEntryKind.POOL;
        }
    }

    /** Two distinct drafters of one pod, selected to play. */
    public record Pairing(DrafterEntry a, DrafterEntry b) {}

    /** Pods that can yield a legal pairing, in file order. */
    private final List<List<DrafterEntry>> eligiblePods;
    private final int drafterCount;
    private final boolean includeMirrors;
    private final Random random;

    public PodTableIndex(List<DrafterEntry> entries, boolean includeMirrors) {
        this(entries, includeMirrors, MyRandom.getRandom());
    }

    PodTableIndex(List<DrafterEntry> entries, boolean includeMirrors, Random random) {
        this.random = random;
        this.drafterCount = entries.size();
        // Fixed once, here: eligibility below and the rejection loop in
        // randomPairing must agree on it, or a single-label pod admitted under
        // one setting spins forever under the other.
        this.includeMirrors = includeMirrors;

        Map<String, List<DrafterEntry>> byPod = new LinkedHashMap<>();
        for (DrafterEntry entry : entries) {
            byPod.computeIfAbsent(entry.draftId(), k -> new ArrayList<>()).add(entry);
        }

        this.eligiblePods = new ArrayList<>();
        for (List<DrafterEntry> pod : byPod.values()) {
            if (canYieldPairing(pod, includeMirrors)) {
                this.eligiblePods.add(pod);
            }
        }
    }

    /** Load a pod table from disk. */
    public static PodTableIndex load(Path podsFile, boolean includeMirrors) throws IOException {
        return new PodTableIndex(PodTableParser.parse(podsFile), includeMirrors);
    }

    /** Total drafters loaded, including those in pods that cannot yield a pairing. */
    public int drafterCount() {
        return drafterCount;
    }

    /** Pods that can yield a pairing under the mirror setting given at construction. */
    public int eligiblePodCount() {
        return eligiblePods.size();
    }

    /**
     * Draw a pod uniformly at random, then two distinct drafters of it uniformly
     * at random, rejecting mirror pairs when they are excluded.
     *
     * <p>Pods that cannot yield a legal pairing are excluded at construction, so
     * the rejection loop always terminates.
     *
     * @return a pairing, or empty when no pod can yield one
     */
    public Optional<Pairing> randomPairing() {
        if (eligiblePods.isEmpty()) {
            return Optional.empty();
        }
        List<DrafterEntry> pod = eligiblePods.get(random.nextInt(eligiblePods.size()));
        while (true) {
            int i = random.nextInt(pod.size());
            int j = random.nextInt(pod.size());
            if (i == j) continue;
            DrafterEntry a = pod.get(i);
            DrafterEntry b = pod.get(j);
            if (includeMirrors || !a.label().equals(b.label())) {
                return Optional.of(new Pairing(a, b));
            }
        }
    }

    /** True when this pod holds two drafters that could legally be paired. */
    private static boolean canYieldPairing(List<DrafterEntry> pod, boolean includeMirrors) {
        if (pod.size() < 2) {
            return false;
        }
        if (includeMirrors) {
            return true;
        }
        String first = pod.get(0).label();
        for (DrafterEntry entry : pod) {
            if (!entry.label().equals(first)) {
                return true;
            }
        }
        return false;  // every drafter shares one label; excluded so the retry terminates
    }
}
