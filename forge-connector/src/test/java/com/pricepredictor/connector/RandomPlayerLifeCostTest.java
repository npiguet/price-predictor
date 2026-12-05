package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.TestBoard;
import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

/** The random player never draws a play that would pay it down to 0 life. */
@ExtendWith(ForgeExtension.class)
class RandomPlayerLifeCostTest {

    private static RandomPlayerController randomPlayerWithNecropotence(int life) {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1,
                new RandomPlayerLobbyPlayer("a", 1.0, new Random(1L)), new LobbyPlayerAi("b", null));
        Player a = game.getPlayers().get(0);
        a.setLife(life, null);
        TestBoard.inPlay(game, a, "Necropotence");
        RandomPlayerController randomPlayer = GamePlayer.randomPlayerOf(game).orElseThrow();
        randomPlayer.attach(game, null, null);
        return randomPlayer;
    }

    @Test
    void aRandomPlayerAtOneLifeIsNeverOfferedPayOneLife() {
        assertNull(randomPlayerWithNecropotence(1).chooseSpellAbilityToPlay());
    }

    @Test
    void aRandomPlayerAtTwoLifeIsOfferedPayOneLife() {
        List<SpellAbility> chosen = randomPlayerWithNecropotence(2).chooseSpellAbilityToPlay();

        assertNotNull(chosen);
        assertEquals("Necropotence", chosen.get(0).getHostCard().getName());
    }
}
