package com.pricepredictor.connector.effects;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Which trigger evaluations are offered to the writer, and how many one line may write. */
class TriggerNegativeSamplerTest {

    /** The one acting line these tests' evaluations name, as the channel keys it. */
    private static final String LINE = new ProvenanceKey(
            "cardsfolder/p/paralyze.txt", 0, TraitKind.TRIGGER, 0, null).describe();

    /** A game's sampler, drawing from the stream a game seeded with 42 would. */
    private static TriggerNegativeSampler negatives() {
        return new TriggerNegativeSampler(new Random(GameRecording.scramble(42L)));
    }

    // ── the trigger negative sample and the per-line cap ───────────────

    /** The evaluations of one mode the writer kept, fired and not fired. */
    private static final class Kept {

        private int fired;
        private int notFired;

        /** One firing evaluation, kept when offered. */
        void fire(TriggerNegativeSampler negatives, String mode) {
            if (negatives.offer(mode, true)) {
                negatives.keep(mode, LINE, true);
                fired++;
            }
        }

        /** One non-fired evaluation, kept when offered unless {@code refused} says downstream refused it. */
        void evaluate(TriggerNegativeSampler negatives, String mode, BooleanSupplier refused) {
            if (negatives.offer(mode, false) && !refused.getAsBoolean()) {
                negatives.keep(mode, LINE, false);
                notFired++;
            }
        }

        void assertLevel() {
            double ratio = (double) notFired / fired;
            assertTrue(Math.abs(ratio - 1.0) < 0.1,
                    "kept " + fired + " fired against " + notFired
                            + " not fired, a ratio of " + ratio);
        }
    }

    /**
     * Drive one mode's evaluations and count what the writer was offered.
     *
     * @param burst how many non-fired evaluations follow each firing
     */
    private static Kept driveTrigger(
            TriggerNegativeSampler negatives, String mode, int burst, int firings) {
        Kept kept = new Kept();
        for (int firing = 0; firing < firings; firing++) {
            kept.fire(negatives, mode);
            for (int i = 0; i < burst; i++) {
                kept.evaluate(negatives, mode, () -> false);
            }
        }
        return kept;
    }

    /**
     * The kept negatives track the kept positives, whatever the population is.
     *
     * <p>A fixed rate cannot hold a ratio: the population ratio varies by
     * mode, board and turn. Two modes with very
     * different burst lengths are driven here, and both have to come out level
     * — a fixed rate fails this by construction, at 1:0.8 for the short burst
     * and 1:0.06 for the long one.
     */
    @Test
    void negativesAreKeptAtAboutOneToOneWhateverTheBurstLength() {
        TriggerNegativeSampler negatives = negatives();
        Kept rare = driveTrigger(negatives, "ChangesZone", 40, 200);
        Kept common = driveTrigger(negatives, "TapsForMana", 3, 200);

        for (Kept kept : List.of(rare, common)) {
            assertTrue(kept.fired > 0 && kept.notFired > 0, "nothing was kept");
            kept.assertLevel();
        }
    }

    /**
     * The ratio holds over what reaches the shard, not over what was offered.
     *
     * <p>An offered negative is refused downstream by the duplicate check or
     * the per-line flood cap far more often than a positive is, and the deficit
     * that leaves standing has to be repaid by the next evaluation: repaid at a
     * lagging rate, it is a lag a game's handful of firings per mode never
     * works off. Three refusals in four is harsher than a real game and the
     * kept sets still come out level.
     */
    @Test
    void negativesStayLevelEvenWhenMostOfThemAreRefusedDownstream() {
        TriggerNegativeSampler negatives = negatives();
        Random refusals = new Random(7);
        Kept kept = new Kept();
        for (int firing = 0; firing < 400; firing++) {
            kept.fire(negatives, "ChangesZone");
            for (int i = 0; i < 20; i++) {
                // A refused record was built and then refused: nothing is kept,
                // and the deficit it was drawn against is still owed.
                kept.evaluate(negatives, "ChangesZone", () -> refusals.nextInt(4) != 0);
            }
        }
        kept.assertLevel();
    }

    /**
     * A deficit that cannot be filled costs a few offers, not all of them.
     *
     * <p>The price of offering on the deficit alone: a mode whose every
     * negative is refused downstream owes one for ever, and each offer costs
     * a key lookup at least -- a snapshot too, wherever the refusal is a
     * duplicate's -- on the hook that fires most often in the collector. The
     * backoff is what keeps that bounded.
     */
    @Test
    void aDeficitThatCanNeverBeFilledStopsSpendingWorkOnItself() {
        TriggerNegativeSampler negatives = negatives();
        negatives.offer("ChangesZone", true);
        negatives.keep("ChangesZone", LINE, true);

        int offered = 0;
        for (int i = 0; i < 20_000; i++) {
            if (negatives.offer("ChangesZone", false)) {
                offered++;   // built, refused downstream, never kept
            }
        }
        assertTrue(offered > 0, "the standing deficit is never abandoned");
        assertTrue(offered < 100,
                "20,000 unfillable evaluations built " + offered + " records");
    }

    /** A mode's balance is its own, so a busy mode cannot starve a quiet one. */
    @Test
    void oneModeDoesNotSpendAnothersBudget() {
        TriggerNegativeSampler negatives = negatives();
        driveTrigger(negatives, "ChangesZone", 40, 200);
        Kept quiet = driveTrigger(negatives, "Untaps", 2, 5);

        assertTrue(quiet.notFired > 0,
                "a quiet mode kept no negatives after a busy one ran");
    }

    /** A fired evaluation is always offered; only negatives are sampled. */
    @Test
    void everyFiredEvaluationIsOffered() {
        TriggerNegativeSampler negatives = negatives();
        for (int i = 0; i < 50; i++) {
            assertTrue(negatives.offer("ChangesZone", true));
        }
    }

    /** And a mode that never fires contributes no negatives, by construction. */
    @Test
    void aModeThatNeverFiresKeepsNoNegatives() {
        TriggerNegativeSampler negatives = negatives();
        for (int i = 0; i < 500; i++) {
            assertFalse(negatives.offer("Untaps", false));
        }
    }

    /**
     * One acting line's negatives are worth a couple of dozen looks in a
     * game, not hundreds; its positives do not spend that cap (their
     * reservoir bounds them).
     */
    @Test
    void oneTriggerLinesNegativesAreCappedPerGame() {
        TriggerNegativeSampler negatives = negatives();
        for (int i = 0; i < 100; i++) {
            negatives.keep("ChangesZone", LINE, true);
        }
        assertTrue(negatives.lineHasRoomForNegative(LINE), "positives spend no negative's room");
        int written = 0;
        for (int i = 0; i < 100; i++) {
            if (negatives.lineHasRoomForNegative(LINE)) {
                negatives.keep("ChangesZone", LINE, false);
                written++;
            }
        }
        assertEquals(24, written);
    }

    /**
     * Asking whether a line has room spends none of it: the cap counts the
     * records written, and the handler asks before it knows whether the
     * record will survive the duplicate check.
     */
    @Test
    void askingALinesCapSpendsNothing() {
        TriggerNegativeSampler negatives = negatives();
        for (int i = 0; i < 100; i++) {
            assertTrue(negatives.lineHasRoomForNegative(LINE));
        }
    }
}
