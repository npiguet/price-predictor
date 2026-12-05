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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The random player makes a mandatory choice a resolving effect asks of it.
 *
 * <p>Forge's {@code AttachAi} answers what an Equipment attaches to with
 * nothing when the creature is "useless" to it (detained, unable to attack or
 * block, tapped for good), whether or not the choice is optional, so a
 * random-player Equip aimed at such a creature resolved doing nothing.
 */
@ExtendWith(ForgeExtension.class)
class RandomPlayerMandatoryChoiceTest {

    @Test
    void aRandomPlayerEquipOntoAUselessCreatureAttaches() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1,
                new RandomPlayerLobbyPlayer("a", 1.0, new Random(1L)), new LobbyPlayerAi("b", null));
        Player a = game.getPlayers().get(0);
        TestBoard.inPlay(game, a, "Plains");
        Card bonesplitter = TestBoard.inPlay(game, a, "Bonesplitter");
        Card bears = TestBoard.inPlay(game, a, "Grizzly Bears");
        bears.detain(game.getPlayers().get(1));
        RandomPlayerController randomPlayer = GamePlayer.randomPlayerOf(game).orElseThrow();
        randomPlayer.attach(game, null, null);

        List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
        assertNotNull(chosen, "the Equip is the player's one play");
        assertEquals("Bonesplitter", chosen.get(0).getHostCard().getName());
        assertTrue(randomPlayer.playChosenSpellAbility(chosen.get(0)), "the Equip is activated");
        game.getStack().resolveStack();

        assertSame(bears, game.getCardState(bonesplitter).getAttachedTo(),
                "the Equipment attaches to the detained creature");
    }
}
