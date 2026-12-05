package com.pricepredictor.connector;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The playtest worker's two line formats: {@link PlaytestMatch} in, {@link PlaytestOutcome} out. */
class PlaytestLineTest {

    @Test
    void aMatchLineIsDeckAThenDeckB() {
        assertEquals(new PlaytestMatch(List.of("Shock", "Mountain"), List.of("Opt")),
                PlaytestMatch.parse("Shock|Mountain;Opt"));
    }

    @Test
    void aMatchLineWithNoDeckBIsRefused() {
        assertThrows(IllegalArgumentException.class,
                () -> PlaytestMatch.parse("Lightning Bolt|Mountain"));
    }

    @Test
    void anOutcomeIsTheWinCountsSemicolonSeparated() {
        assertEquals("4;3", new PlaytestOutcome(4, 3).toLine());
    }

    @Test
    void theFillerCountsNoGames() {
        assertEquals("0;0", PlaytestOutcome.NONE.toLine());
    }

    @Test
    void aPlayedMatchWritesEachSidesWins() {
        GamePlayer.PlayedMatch played = new GamePlayer.PlayedMatch(List.of(
                new GamePlayer.GameOutcome(Side.B, Side.A, List.of(), List.of()),
                new GamePlayer.GameOutcome(Side.A, Side.B, List.of(), List.of()),
                new GamePlayer.GameOutcome(Side.B, Side.A, List.of(), List.of())), 12, false);

        assertEquals(new PlaytestOutcome(1, 2), PlaytestOutcome.of(played));
    }

    @Test
    void aNegativeWinCountIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> new PlaytestOutcome(-1, 0));
    }
}
