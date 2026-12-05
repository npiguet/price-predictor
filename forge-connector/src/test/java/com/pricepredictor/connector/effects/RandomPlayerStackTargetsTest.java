package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import com.pricepredictor.connector.RandomPlayerController;
import com.pricepredictor.connector.RandomPlayerLobbyPlayer;
import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import static com.pricepredictor.connector.effects.RecordEvents.eventTypes;
import static com.pricepredictor.connector.effects.RecordPicks.only;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The random player aiming a play at a spell on the stack,
 * end to end on the real engine: the player draws the counterspell, draws its
 * target, casts it, and the stack resolves.
 *
 * <p>The player's only playable spell is the counterspell and {@code P} is one,
 * so the play and its target are the random draw's, never the AI's.
 */
@ExtendWith(ForgeExtension.class)
class RandomPlayerStackTargetsTest {

    private static final String WHY = "to record the countering clause's effect half";
    private static final String NEGATE = "cardsfolder/n/negate.txt";

    @TempDir
    Path tempDir;

    /** Player A random with {@code P} one, in A's second main phase, two Islands untapped. */
    private static Game gameWithRandomPlayerA(long seed) {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN2,
                new RandomPlayerLobbyPlayer("a", 1.0, new Random(seed)),
                new LobbyPlayerAi("b", null));
        Player a = game.getPlayers().get(0);
        TestBoard.inPlay(game, a, "Island");
        TestBoard.inPlay(game, a, "Island");
        return game;
    }

    private static RandomPlayerController randomPlayerOf(Player player) {
        RandomPlayerController randomPlayer = (RandomPlayerController) player.getController();
        randomPlayer.attach(player.getGame(), null, null);
        return randomPlayer;
    }

    /** The player's one play, drawn and cast, then the stack resolved to empty. */
    private static void playAndResolve(Game game, RandomPlayerController randomPlayer, String card) {
        List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
        assertEquals(card, chosen.get(0).getHostCard().getName());
        assertTrue(randomPlayer.playChosenSpellAbility(chosen.get(0)), "the draw finds the spell");
        while (!game.getStack().isEmpty()) {
            game.getStack().resolveStack();
            game.getAction().checkStateEffects(false);
        }
    }

    private static boolean holds(Player player, ZoneType zone, String name) {
        return player.getCardsIn(zone).stream().anyMatch(c -> c.getName().equals(name));
    }

    /**
     * Negate the player casts at a Lightning Bolt aimed at it: its effect half
     * holds the Bolt's {@code spell_countered}, and the Bolt never deals its
     * damage. With the Bolt's card drawn as the target, Negate resolved
     * doing nothing and the Bolt then resolved.
     */
    @Test
    void negateTheRandomPlayerDrewCountersTheInstant() throws Throwable {
        Game game = gameWithRandomPlayerA(1L);
        Player a = game.getPlayers().get(0);
        Player b = game.getPlayers().get(1);
        TestBoard.inHand(game, a, "Negate");
        RandomPlayerController randomPlayer = randomPlayerOf(a);

        List<String> all = ShardRun.recordsWithClauseHook(tempDir, game, WHY, () -> {
            TestBoard.cast(game, TestBoard.inHand(game, b, "Lightning Bolt"), b, a);
            playAndResolve(game, randomPlayer, "Negate");
            TestBoard.nextStep(game);
        });

        assertEquals(20, a.getLife(), "the Bolt did not resolve");
        assertTrue(holds(b, ZoneType.Graveyard, "Lightning Bolt"), "the Bolt was countered");
        String countering = only(all, "resolution", NEGATE);
        assertTrue(eventTypes(countering).contains("spell_countered"), countering);
    }

    /**
     * Essence Scatter at a creature spell can be drawn, and counters it: no
     * card of the stack zone was ever its candidate, so every draw failed and
     * the player could never counter a permanent spell.
     */
    @Test
    void essenceScatterTheRandomPlayerDrewCountersTheCreatureSpell() {
        for (long seed = 1; seed <= 3; seed++) {
            Game game = gameWithRandomPlayerA(seed);
            Player a = game.getPlayers().get(0);
            Player b = game.getPlayers().get(1);
            TestBoard.inHand(game, a, "Essence Scatter");
            SpellAbility bears = TestBoard.castUntargeted(game, b, "Grizzly Bears");
            Card bearsCard = bears.getHostCard();
            RandomPlayerController randomPlayer = randomPlayerOf(a);

            playAndResolve(game, randomPlayer, "Essence Scatter");

            assertTrue(holds(b, ZoneType.Graveyard, bearsCard.getName()), "seed " + seed + ": countered");
            assertTrue(b.getCardsIn(ZoneType.Battlefield).isEmpty(), "seed " + seed + ": never resolved");
        }
    }
}
