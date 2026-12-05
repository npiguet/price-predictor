package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.TestBoard;
import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A "Pay X life" cost is judged at the X the player announced: Bond of Agony
 * ("As an additional cost, pay X life") at 2 life with five Swamps never
 * pays the player to 0, and a draw of an X below its life is still made.
 */
@ExtendWith(ForgeExtension.class)
class RandomPlayerLifeXTest {

    private static final int SEEDS = 30;

    @Test
    void aPayXLifeCostNeverPaysTheRandomPlayerToZeroAndAnXBelowItsLifeIsStillPlayed() {
        int played = 0;
        for (long seed = 1; seed <= SEEDS; seed++) {
            Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1,
                    new RandomPlayerLobbyPlayer("a", 1.0, new Random(seed)), new LobbyPlayerAi("b", null));
            Player a = game.getPlayers().get(0);
            a.setLife(2, null);
            for (int i = 0; i < 5; i++) {
                TestBoard.inPlay(game, a, "Swamp");
            }
            Card bond = TestBoard.inHand(game, a, "Bond of Agony");
            RandomPlayerController randomPlayer = GamePlayer.randomPlayerOf(game).orElseThrow();
            randomPlayer.attach(game, null, null);

            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            if (chosen != null && randomPlayer.playChosenSpellAbility(chosen.get(0))) {
                played++;
            }

            String where = "seed " + seed + " life " + a.getLife() + " bond in "
                    + game.getCardState(bond).getZone();
            assertTrue(a.getLife() >= 1, where);
        }
        assertTrue(played > 0, "an X below the life is drawn in some of " + SEEDS + " seeds");
    }
}
