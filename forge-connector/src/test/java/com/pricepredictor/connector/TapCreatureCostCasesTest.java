package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.PlayabilityVerdict;
import com.pricepredictor.connector.effects.PriorityCandidates;
import com.pricepredictor.connector.effects.TestBoard;
import forge.ai.LobbyPlayerAi;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.cost.Cost;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The creatures a cost's tap parts take are counted once across the whole
 * payment, in the cases {@link TapCreatureCostTest} leaves: a creature that
 * convokes is not also the tap part's creature, two tap parts take different
 * creatures, and a tap part the draw cannot express leaves the mana its
 * creatures.
 *
 * <p>No card script combines a keyword payer, or two tap parts, with a tap
 * part and mana, so those two boards give a real card a cost put together
 * here ({@code setPayCosts}). The third board is real: Mossbridge Troll's
 * total-power tap part, made to cost mana by Suppression Field. It passes
 * without a change of the player, because the AI's own choice for that part
 * leaves the mana to the other creatures; a type-sharing tap part
 * (Weight of Conscience) is never paid by the AI at all
 * ({@code AiCostDecision.visit(CostTapType)} returns null for it).
 */
@ExtendWith(ForgeExtension.class)
class TapCreatureCostCasesTest {

    private static final int SEEDS = 12;

    private static Game gameWith(long seed) {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1,
                new RandomPlayerLobbyPlayer("a", 1.0, new Random(seed)), new LobbyPlayerAi("b", null));
        GamePlayer.randomPlayerOf(game).orElseThrow().attach(game, null, null);
        return game;
    }

    private static SpellAbility candidateOf(Game game, Player a, String host) {
        return PriorityCandidates.candidatesOf(game, a).stream()
                .map(PriorityCandidates.Candidate::ability)
                .filter(sa -> sa.getHostCard().getName().equals(host))
                .findFirst().orElseThrow();
    }

    private static void inPlay(Game game, Player a, String name, int times) {
        for (int i = 0; i < times; i++) {
            TestBoard.inPlay(game, a, name);
        }
    }

    // ── a convoking creature is not also the tap part's creature ────────

    /** Siege Wurm ({5}{G}{G}, convoke) given "tap an untapped creature you control". */
    private static boolean wurmAffordableWith(int bears) {
        Game game = gameWith(1L);
        Player a = game.getPlayers().get(0);
        inPlay(game, a, "Forest", 2);
        inPlay(game, a, "Grizzly Bears", bears);
        Card wurm = TestBoard.inHand(game, a, "Siege Wurm");
        SpellAbility cast = wurm.getSpellPermanent();
        cast.setPayCosts(new Cost("5 G G tapXType<1/Creature>", false));
        return PlayabilityVerdict.of(candidateOf(game, a, "Siege Wurm"), a).affordable();
    }

    @Test
    void fiveCreaturesCannotConvokeFiveAndBeTheOneTheTapPartTaps() {
        assertFalse(wurmAffordableWith(5));
    }

    @Test
    void aSixthCreatureIsTheOneTheTapPartTaps() {
        assertTrue(wurmAffordableWith(6));
    }

    // ── a tap part the draw cannot express ──────────────────────────────

    /**
     * Mossbridge Troll ("tap any number of untapped creatures you control other
     * than Mossbridge Troll with total power 10 or greater"), with Suppression
     * Field making it cost {2}: Craw Wurm, Hill Giant and Llanowar Elves are
     * the 6 + 3 + 1 power the cost needs, so the Elves are tapped for the
     * cost and the two Forests make the mana.
     */
    @Test
    void aTotalPowerTapPartLeavesTheManaToTheOtherCreatures() {
        for (long seed = 1; seed <= SEEDS; seed++) {
            Game game = gameWith(seed);
            Player a = game.getPlayers().get(0);
            TestBoard.inPlay(game, a, "Suppression Field");
            TestBoard.inPlay(game, a, "Mossbridge Troll");
            Card wurm = TestBoard.inPlay(game, a, "Craw Wurm");
            Card giant = TestBoard.inPlay(game, a, "Hill Giant");
            Card elves = TestBoard.inPlay(game, a, "Llanowar Elves");
            Card otherElves = TestBoard.inPlay(game, a, "Llanowar Elves");
            Card lastElves = TestBoard.inPlay(game, a, "Llanowar Elves");
            RandomPlayerController randomPlayer = GamePlayer.randomPlayerOf(game).orElseThrow();

            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            assertNotNull(chosen, "seed " + seed);
            boolean made = randomPlayer.playChosenSpellAbility(chosen.get(0));

            String where = "seed " + seed + " made=" + made;
            assertTrue(made, where);
            assertTrue(wurm.isTapped() && giant.isTapped(), where);
            assertTrue(elves.isTapped() && otherElves.isTapped() && lastElves.isTapped(), where + ": one Elf for the cost, two for the mana");
        }
    }

    // ── two tap parts ───────────────────────────────────────────────────

    /**
     * Revelsong Horn's {1}, {T} given a second tap part, "tap an untapped Bear
     * you control" (a second part of the same type would be merged into the
     * first when the cost is parsed).
     */
    @Test
    void twoTapPartsTapDifferentCreatures() {
        for (long seed = 1; seed <= SEEDS; seed++) {
            Game game = gameWith(seed);
            Player a = game.getPlayers().get(0);
            inPlay(game, a, "Forest", 1);
            Card one = TestBoard.inPlay(game, a, "Grizzly Bears");
            Card two = TestBoard.inPlay(game, a, "Grizzly Bears");
            Card horn = TestBoard.inPlay(game, a, "Revelsong Horn");
            for (SpellAbility sa : horn.getSpellAbilities()) {
                sa.setPayCosts(new Cost("1 T tapXType<1/Creature> tapXType<1/Bear>", true));
            }
            RandomPlayerController randomPlayer = GamePlayer.randomPlayerOf(game).orElseThrow();

            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            assertNotNull(chosen, "seed " + seed);
            boolean made = randomPlayer.playChosenSpellAbility(chosen.get(0));

            assertTrue(made, "seed " + seed);
            assertTrue(game.getCardState(one).isTapped() && game.getCardState(two).isTapped(), "seed " + seed);
        }
    }
}
