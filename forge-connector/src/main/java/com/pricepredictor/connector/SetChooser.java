package com.pricepredictor.connector;

import java.util.List;
import java.util.Random;

/**
 * The set each pool or draft is opened from: the one the caller named, or a
 * fresh uniform draw over the sealed-legal sets every time.
 *
 * <p>The sealed-legal sets are computed once, at construction, and only when no
 * set is named; the random source is touched only by a draw, so a named set
 * leaves its stream exactly as it was.
 */
final class SetChooser {

    private final String namedSet;
    private final List<String> sealedLegalSets;
    private final Random random;

    private SetChooser(String namedSet, List<String> sealedLegalSets, Random random) {
        this.namedSet = namedSet;
        this.sealedLegalSets = sealedLegalSets;
        this.random = random;
    }

    /**
     * A chooser for {@code namedSet}, or for a random sealed-legal set per call
     * when it is null.
     *
     * @throws IllegalStateException when no set is named and none is sealed-legal
     */
    static SetChooser of(String namedSet, Random random) {
        if (namedSet != null) {
            return new SetChooser(namedSet, List.of(), random);
        }
        List<String> sealedLegal = BoosterTemplates.sealedLegalSets();
        if (sealedLegal.isEmpty()) {
            throw new IllegalStateException("no sealed-legal sets found");
        }
        return new SetChooser(null, sealedLegal, random);
    }

    /** True when every call draws a set rather than returning the named one. */
    boolean isRandom() {
        return namedSet == null;
    }

    /** How many sets a draw chooses among; zero for a named set. */
    int sealedLegalCount() {
        return sealedLegalSets.size();
    }

    /** The named set, or one sealed-legal set drawn uniformly. */
    String next() {
        return namedSet != null
                ? namedSet
                : sealedLegalSets.get(random.nextInt(sealedLegalSets.size()));
    }
}
