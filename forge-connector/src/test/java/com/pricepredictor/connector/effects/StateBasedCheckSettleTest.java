package com.pricepredictor.connector.effects;

import com.google.common.eventbus.Subscribe;
import com.pricepredictor.connector.ForgeExtension;
import forge.game.Game;
import forge.game.GameStage;
import forge.game.card.Card;
import forge.game.event.GameEventCardStatsChanged;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link StateBasedCheck#settle} runs the state-based loop as a real game's
 * priority does (Forge's {@code PhaseHandler.checkStateBasedEffectsUnobserved}):
 * the check again while triggers went onto the stack, and the stat changes of
 * the passes published once at its end. A bare {@code checkStateEffects} call
 * does neither, which is how a forced resolution used to run it.
 */
@ExtendWith(ForgeExtension.class)
class StateBasedCheckSettleTest {

    /** The names of the cards each stats event named. */
    private static final class StatsEvents {
        final List<String> named = new ArrayList<>();

        @Subscribe
        public void onStats(GameEventCardStatsChanged event) {
            event.cards().forEach(card -> named.add(card.getName()));
        }
    }

    /** A Goblin King with lethal damage, a Goblin Piker it pumps, and a Blood Artist, the opponent's. */
    private static Game lordWithLethalDamage() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        game.setAge(GameStage.Play);
        Player owner = game.getPlayers().get(1);
        Card king = TestBoard.inPlay(game, owner, "Goblin King");
        TestBoard.inPlay(game, owner, "Goblin Piker");
        TestBoard.inPlay(game, owner, "Blood Artist");
        game.getAction().checkStaticAbilities();
        king.setDamage(2);
        game.getTriggerHandler().resetActiveTriggers(false, null);
        game.copyLastState();
        return game;
    }

    /** The lord dies, the Goblin it pumped is named in a stats event, and the lord's dies trigger is on the stack. */
    @Test
    void aLordsDeathPublishesTheStatChangeAndPutsItsTriggerOnTheStack() {
        Game game = lordWithLethalDamage();
        StatsEvents stats = new StatsEvents();
        game.subscribeToEvents(stats);

        StateBasedCheck.settle(game);

        Player owner = game.getPlayers().get(1);
        assertEquals(List.of("Goblin Piker", "Blood Artist"),
                owner.getCardsIn(ZoneType.Battlefield).stream().map(Card::getName).toList());
        assertEquals(1, owner.getCreaturesInPlay().get(0).getNetToughness(), "the Goblin lost its +1/+1");
        assertTrue(stats.named.contains("Goblin Piker"), stats.named.toString());
        assertEquals(1, game.getStack().size(), "Blood Artist's trigger was put on the stack");
    }

    /** The check the probes and the fork premise run adds no trigger to the stack: it is not the loop. */
    @Test
    void theBareCheckLeavesTheTriggersAlone() {
        Game game = lordWithLethalDamage();

        StateBasedCheck.run(game);

        assertEquals(0, game.getStack().size());
    }
}
